from dataclasses import asdict, dataclass
from pathlib import Path
import hashlib
import json
from PIL import Image, ImageOps
import torch
from torch import Tensor
from .image_data import image_sha256
from .latent_graph_lm import LatentGraphLM, VisualLatents


RESET_PROMPT = '''Describe the visible scene as a relational graph with objects, visible attributes, and directed relationships. Return only a compact JSON object with "nodes" and "edges". Nodes have exactly "id", "label", "attributes". Edges have exactly "source", "predicate", "target". Use separate nodes for distinct individuals even when their categories match. References are temporary addresses, not properties. Use short category and visible-property strings. Include supported spatial, action and ownership relations. Several predicates may hold for an ordered pair. Isolated objects remain nodes. Unidentified objects have label "unknow". No boxes, confidence, negations, uncertain assertions, self-relations or duplicate edges. This is a positive scene description: omitted facts are unannotated, not false. Stop after the complete JSON. A supplied training description ends its annotation scope, not the visible world.'''


@dataclass(frozen=True)
class NativeFeatureContract:
    model_id: str = 'Qwen/Qwen3-VL-4B-Instruct'
    revision: str = 'ebb281ec70b05090aa6165b016eac8ec08e71b17'
    image_side: int = 384
    tokens: int = 144
    channels: int = 2560
    levels: tuple[str, ...] = ('final', 'deepstack_5', 'deepstack_11', 'deepstack_17')
    preprocessing: str = 'RGB_bicubic_letterbox_384_gray127_v1'
    normalization: str = 'native_raw_no_l2'

    def fingerprint(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()

    def validate(self, features: Tensor) -> None:
        if tuple(features.shape) != (len(self.levels), self.tokens, self.channels):
            raise ValueError(f'Native feature shape {tuple(features.shape)} differs from fixed contract')
        if not torch.isfinite(features).all():
            raise ValueError('Native feature contract forbids nonfinite values')


@dataclass
class NativeFeatureRecord:
    levels: Tensor
    latents: VisualLatents
    image_sha256: str
    contract_checksum: str

    def values(self, arm: str) -> Tensor:
        if arm == 'spatial':
            return self.levels
        if arm == 'pooled':
            return self.levels.mean(1, keepdim=True)
        raise ValueError('Feature arm must be pooled or spatial')

    def parser_latents(self, arm: str) -> VisualLatents:
        if arm not in {'pooled','spatial'}:
            raise ValueError('Feature arm must be pooled or spatial')
        return self.latents.controlled('pooled' if arm == 'pooled' else 'correct')

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix('.tmp')
        torch.save({'format': 'relational_native_features_v1', 'levels': self.levels,
                    'latents': self.latents.__dict__, 'image_sha256': self.image_sha256,
                    'contract_checksum': self.contract_checksum}, temporary)
        temporary.replace(path)

    @classmethod
    def load(cls, path: Path, contract: NativeFeatureContract) -> 'NativeFeatureRecord':
        payload = torch.load(path, weights_only=True, map_location='cpu')
        if payload['format'] != 'relational_native_features_v1' or payload['contract_checksum'] != contract.fingerprint():
            raise ValueError('Frozen native cache contract/revision differs; select a new cache')
        record = cls(payload['levels'], VisualLatents(**payload['latents']), payload['image_sha256'], payload['contract_checksum'])
        contract.validate(record.levels)
        actual = torch.stack([record.latents.pooled, *record.latents.deepstack])
        if not torch.equal(actual, record.levels) or record.latents.image_hash != record.image_sha256:
            raise ValueError('Parser input and reconstruction target do not contain the identical native feature package')
        return record


def configure_reset_prompt(controller: LatentGraphLM) -> None:
    controller.prompt_hash = hashlib.sha256(RESET_PROMPT.encode()).hexdigest()
    controller.allowed_prompt_hashes = {controller.prompt_hash}


@torch.inference_mode()
def extract_native_features(controller: LatentGraphLM, path: Path,
                            contract: NativeFeatureContract) -> NativeFeatureRecord:
    if controller.revision != contract.revision or controller.model_id != contract.model_id:
        raise ValueError('Native feature contract must match the actual frozen checkpoint')
    configure_reset_prompt(controller)
    with Image.open(path) as source:
        picture = ImageOps.pad(source.convert('RGB'), (contract.image_side, contract.image_side),
                               method=Image.Resampling.BICUBIC, color=(127, 127, 127))
    messages = [{'role': 'user', 'content': [{'type': 'image', 'image': picture}, {'type': 'text', 'text': RESET_PROMPT}]}]
    data = controller.processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                    return_dict=True, return_tensors='pt').to(controller.device)
    expected_grid = torch.tensor([[1, contract.image_side // 16, contract.image_side // 16]], device=controller.device)
    if not torch.equal(data['image_grid_thw'], expected_grid):
        raise ValueError(f'Image preprocessing changed the fixed grid: {data["image_grid_thw"].tolist()}')
    visual = controller.model.model.visual
    output = visual(data['pixel_values'].to(controller.model.dtype), grid_thw=data['image_grid_thw'], return_dict=True)
    values = torch.stack([output.pooler_output, *output.deepstack_features]).detach().cpu().clone()
    contract.validate(values)
    checksum = image_sha256(path)
    latents = VisualLatents({k: v.detach().cpu().clone() for k, v in data.items() if k != 'pixel_values'},
                           values[0], list(values[1:]), contract.revision, checksum,
                           controller.prompt_hash, visual.spatial_merge_size)
    return NativeFeatureRecord(values, latents, checksum, contract.fingerprint())
