from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import re
import time
from typing import Callable
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from PIL import Image
from .graph_descriptions import graph_descriptions
from .image_data import image_sha256
from .schema import SceneGraph
from .json_grammar import JSONGrammar, RELATION_SCOPE, edge_schema, graph_schema
from .latent_graph_policy import GraphPolicyTrace, adapters_enabled


class GraphSampleError(ValueError):
    pass


PARSER_PROMPT = '''Describe the SALIENT PHYSICAL SCENE as a compact PARTIAL semantic graph. Return only one compact JSON object with exactly the fields "nodes" and "edges".
"nodes" is a list of objects with exactly "id" (a unique string), "label" (a category string), and "attributes" (a list of visible-property strings).
"edges" is a list of objects with exactly "source" (an existing node id), "predicate" (a directed-relation string), and "target" (a different existing node id).
Choose the clearly visible main physical objects and their key supported relationships. A sign or menu is one physical surface; names of products printed on it are NOT depicted physical objects. Do not enumerate menu entries, words, letters, scratches or speculative parts. Attribute strings must be actual visible VALUES, such as "black", "round" or "wooden", never generic field names such as "color", "type" or "brand". Each distinct individual is a separate node, including individuals of the same category. Use ids n0, n1, etc., and reuse each reference for every relation about that SAME individual. IDs are temporary addresses, not properties. Use short ordinary category names and short predicates. Unidentified visible things have label "unknow". Never output coordinates, confidence, absent facts, uncertain assertions, self-relations, or duplicate edges. Several predicates may hold for one ordered pair. Omitted facts are unannotated: this is a compact scene abstraction, not an exhaustive inventory. Finish the JSON after the main scene is described. Do not add prose, markdown or repeated entries.'''


def registered_coco_pixels(path: str | Path, expected_hash: str, cache: Path) -> Path:
    import requests
    original = Path(path)
    if original.exists():
        if image_sha256(original) != expected_hash:
            raise ValueError('Registered source pixels changed; refuse to reuse a frozen target')
        return original
    if original.parent.name not in {'train2017', 'val2017'} or not re.fullmatch(r'\d{12}\.jpg', original.name):
        raise FileNotFoundError('Source image is unavailable; exact mirror is restricted to registered COCO JPEGs')
    cache.mkdir(parents=True, exist_ok=True)
    destination = cache / original.name
    if destination.exists():
        if image_sha256(destination) != expected_hash:
            raise ValueError('Cached COCO mirror differs from the registered original SHA256')
        return destination
    url = f'https://s3.amazonaws.com/images.cocodataset.org/{original.parent.name}/{original.name}'
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    if hashlib.sha256(response.content).hexdigest() != expected_hash:
        raise ValueError('Official COCO mirror differs from registered source bytes; refuse changed image')
    temporary = destination.with_suffix('.tmp')
    temporary.write_bytes(response.content)
    temporary.replace(destination)
    return destination


@dataclass
class VisualLatents:
    tensors: dict[str, Tensor]
    pooled: Tensor
    deepstack: list[Tensor]
    revision: str
    image_hash: str
    prompt_hash: str
    spatial_merge_size: int

    def controlled(self, mode: str) -> 'VisualLatents':
        if mode not in {'correct', 'pooled', 'zero'}:
            raise ValueError('Visual control must be correct, pooled or zero')
        def convert(value: Tensor) -> Tensor:
            if mode == 'pooled':
                return value.mean(0, keepdim=True).expand_as(value).clone()
            return torch.zeros_like(value) if mode == 'zero' else value
        return VisualLatents(self.tensors, convert(self.pooled), [convert(v) for v in self.deepstack],
            self.revision, self.image_hash, self.prompt_hash, self.spatial_merge_size)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({'format': 'native_visual_latents_v1', 'tensors': self.tensors, 'pooled': self.pooled,
            'deepstack': self.deepstack, 'revision': self.revision, 'image_hash': self.image_hash,
            'prompt_hash': self.prompt_hash, 'spatial_merge_size': self.spatial_merge_size}, path)

    @classmethod
    def load(cls, path: Path) -> 'VisualLatents':
        data = torch.load(path, weights_only=True, map_location='cpu')
        if data.pop('format') != 'native_visual_latents_v1':
            raise ValueError('Unsupported native visual latent format')
        return cls(**data)


class CachedVisionTower(nn.Module):
    def __init__(self, latents: VisualLatents, device: torch.device):
        super().__init__()
        self.register_buffer('pooled', latents.pooled.to(device).clone(), persistent=False)
        self.deepstack = [value.to(device).clone() for value in latents.deepstack]
        self.spatial_merge_size = latents.spatial_merge_size
        self.calls = 0

    @property
    def dtype(self):
        return self.pooled.dtype

    def forward(self, pixel_values: Tensor, **kwargs):
        from transformers.models.qwen3_vl.modeling_qwen3_vl import BaseModelOutputWithDeepstackFeatures
        if torch.count_nonzero(pixel_values):
            raise ValueError('Cached-latent parser must receive constant dummy pixels, never real pixels')
        self.calls += 1
        return BaseModelOutputWithDeepstackFeatures(pooler_output=self.pooled, deepstack_features=self.deepstack)


def strip_json_fence(text: str) -> str:
    value = text.strip()
    if value.startswith('```json\n') and value.endswith('```'):
        value = value[len('```json\n'):-3].strip()
    return value


def parse_graph_json(text: str) -> SceneGraph:
    raw = json.loads(strip_json_fence(text))
    if not isinstance(raw, dict) or set(raw) != {'nodes', 'edges'}:
        raise ValueError('Generated graph must contain exactly nodes and edges; retain failed raw output')
    for node in raw['nodes']:
        if set(node) != {'id', 'label', 'attributes'}:
            raise ValueError('Generated nodes may contain only identity references, labels and binary attributes')
        if node['label'].strip().lower() in {'unknown', 'unknown object', 'unidentified object'}:
            node['label'] = 'unknow'
    for edge in raw['edges']:
        if set(edge) != {'source', 'predicate', 'target'}:
            raise ValueError('Generated edges may contain only directed endpoints and a predicate')
    graph = SceneGraph.model_validate(raw)
    if not graph.nodes:
        raise ValueError('Generated graph has no observed semantic scope')
    return graph.symbols_only()


class LatentGraphLM:
    def __init__(self, model_id: str, revision: str, device: str = 'cuda', max_pixels: int = 262144,
                 local_model_path: str | None = None):
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        self.device = torch.device(device)
        self.model_id, self.revision, self.max_pixels = model_id, revision, max_pixels
        location = local_model_path or model_id
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(location, revision=revision,
            dtype=torch.bfloat16, attn_implementation='sdpa', local_files_only=True).to(device).eval().requires_grad_(False)
        self.processor = AutoProcessor.from_pretrained(location, revision=revision, local_files_only=True,
            size={'shortest_edge': min(65536, max_pixels), 'longest_edge': max_pixels})
        self.prompt_hash = hashlib.sha256(PARSER_PROMPT.encode()).hexdigest()
        self.allowed_prompt_hashes = {self.prompt_hash}
        self.vocabulary_checksum = hashlib.sha256(json.dumps({'pretrained_tokenizer': self.processor.tokenizer.get_vocab(),
            'symbol_schema': graph_schema()}, sort_keys=True).encode()).hexdigest()
        self.last_vision_cache_calls = 0
        self.last_generation: dict = {}
        self.progress_callback: Callable[[dict], None] | None = None
        self.grammar: JSONGrammar | None = None
        self.record_policy_trace = False
        self.policy_trace: list[GraphPolicyTrace] = []

    @torch.inference_mode()
    def encode_image(self, path: str | Path) -> VisualLatents:
        with Image.open(path) as source:
            picture = source.convert('RGB')
        messages = [{'role': 'user', 'content': [{'type': 'image', 'image': picture}, {'type': 'text', 'text': PARSER_PROMPT}]}]
        data = self.processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors='pt').to(self.device)
        output = self.model.model.visual(data['pixel_values'].to(self.model.dtype), grid_thw=data['image_grid_thw'], return_dict=True)
        tensors = {key: value.cpu() for key, value in data.items() if key != 'pixel_values'}
        return VisualLatents(tensors, output.pooler_output.cpu(), [v.cpu() for v in output.deepstack_features],
            self.revision, image_sha256(path), self.prompt_hash, self.model.model.visual.spatial_merge_size)

    @contextmanager
    def cached_vision(self, latents: VisualLatents):
        if latents.revision != self.revision or latents.prompt_hash not in self.allowed_prompt_hashes:
            raise ValueError('Native latent cache revision/prompt differs from this pretrained parser')
        original = self.model.model.visual
        cached = CachedVisionTower(latents, self.device)
        self.model.model.visual = cached
        self.model.model.rope_deltas = None
        try:
            yield
        finally:
            self.last_vision_cache_calls = cached.calls
            self.model.model.visual = original

    @torch.inference_mode()
    def generate_text(self, latents: VisualLatents, sample: bool = False, temperature: float = .7,
                      chunk_tokens: int = 1024, token_budget: int = 8192,
                      output_schema: dict | None = None) -> tuple[str, Tensor]:
        if chunk_tokens < 1 or token_budget < 1:
            raise ValueError('Generation continuation budgets must be positive')
        self.last_generation = {}
        inputs = {key: value.to(self.device) for key, value in latents.tensors.items()}
        initial_length = inputs['input_ids'].shape[-1]
        context = self.model.config.text_config.max_position_embeddings
        if initial_length + token_budget > context:
            raise ValueError('Graph generation budget exceeds native context; no graph may be truncated')
        eos = self.model.generation_config.eos_token_id
        eos = {eos} if isinstance(eos, int) else set(eos)
        prefix_allowed = None
        if output_schema is not None:
            if self.grammar is None:
                self.grammar = JSONGrammar(self.processor.tokenizer, sorted(eos))
            prefix_allowed = self.grammar.prefix_function(output_schema)
        criteria = None
        if self.progress_callback is not None:
            from transformers import StoppingCriteria, StoppingCriteriaList
            callback, tokenizer, controller = self.progress_callback, self.processor.tokenizer, self
            started = time.monotonic()
            class Progress(StoppingCriteria):
                def __call__(self, input_ids, scores, **kwargs):
                    count = input_ids.shape[-1] - initial_length
                    if count % 128 == 0:
                        retained = input_ids[0, initial_length:].detach().cpu()
                        controller.last_generation = {'text': tokenizer.decode(retained, skip_special_tokens=True), 'tokens': retained}
                        callback({'generated_tokens': count, 'seconds': time.monotonic() - started,
                            'tail': tokenizer.decode(input_ids[0, -128:], skip_special_tokens=True)})
                    return torch.zeros(input_ids.shape[0], device=input_ids.device, dtype=torch.bool)
            criteria = StoppingCriteriaList([Progress()])
        with self.cached_vision(latents):
            while inputs['input_ids'].shape[-1] - initial_length < token_budget:
                remaining = token_budget - (inputs['input_ids'].shape[-1] - initial_length)
                arguments = {'do_sample': sample, 'max_new_tokens': min(chunk_tokens, remaining), 'use_cache': True}
                if sample:
                    arguments.update(temperature=temperature, top_p=1., top_k=0)
                outputs = self.model.generate(**inputs, pixel_values=torch.zeros(1, device=self.device),
                    stopping_criteria=criteria, prefix_allowed_tokens_fn=prefix_allowed, **arguments)
                if int(outputs[0, -1]) in eos:
                    tokens = outputs[0, initial_length:].cpu()
                    text = self.processor.tokenizer.decode(tokens, skip_special_tokens=True)
                    self.last_generation = {'text': text, 'tokens': tokens}
                    if self.record_policy_trace:
                        self.policy_trace.append(GraphPolicyTrace(latents, tokens, output_schema, temperature, sample))
                    return text, tokens
                added = outputs.shape[-1] - inputs['input_ids'].shape[-1]
                inputs['input_ids'] = outputs
                inputs['attention_mask'] = torch.cat([inputs['attention_mask'], torch.ones(1, added, device=self.device, dtype=torch.long)], -1)
                if 'mm_token_type_ids' in inputs:
                    inputs['mm_token_type_ids'] = torch.cat([inputs['mm_token_type_ids'], torch.zeros(1, added, device=self.device, dtype=torch.long)], -1)
                self.model.model.rope_deltas = None
        text = self.processor.tokenizer.decode(inputs['input_ids'][0, initial_length:], skip_special_tokens=True)
        self.last_generation = {'text': text, 'tokens': inputs['input_ids'][0, initial_length:].cpu()}
        if self.record_policy_trace:
            self.policy_trace.append(GraphPolicyTrace(latents, self.last_generation['tokens'], output_schema, temperature, sample))
        raise GraphSampleError(f'Incomplete graph generation at explicit token budget; no partial graph accepted. Raw output: {text}')

    def generate(self, latents: VisualLatents, **kwargs) -> tuple[SceneGraph, str, Tensor]:
        text, tokens = self.generate_text(latents, output_schema=graph_schema(), **kwargs)
        return parse_graph_json(text), text, tokens

    def generate_inventory(self, latents: VisualLatents, **kwargs) -> tuple[SceneGraph, str, Tensor]:
        prompt = '''Return only a compact JSON object with exactly one key "nodes". List the salient visible PHYSICAL objects, each with exactly "id", "label" and "attributes". IDs are n0,n1,...; labels are ordinary object categories; attributes are actual visible values such as "black" or "wooden", never field names like "type" or "color". Printed names of menu products are not depicted physical objects. Do not enumerate text words or speculative parts. Distinct visible individuals remain separate occurrences. Unidentified visible objects use label "unknow". This is a partial object/attribute inventory, not exhaustive scene truth. Do not output any relationships or an edges key. No coordinates, confidences, prose or repeated entries.'''
        text, tokens = self.generate_text(self.retask(latents, prompt), output_schema=graph_schema(inventory_only=True), **kwargs)
        try:
            raw = json.loads(strip_json_fence(text))
            if set(raw) != {'nodes'}:
                raise ValueError('Inventory-only output must contain nodes only')
            graph = parse_graph_json(json.dumps({'nodes': raw['nodes'], 'edges': []}))
        except (ValueError, TypeError) as error:
            raise GraphSampleError(f'Invalid sampled inventory: {error}; raw output retained in last_generation') from error
        if graph.edges:
            raise ValueError('Object-only bottleneck generated relations outside its declared scope')
        return graph, text, tokens

    def retask(self, latents: VisualLatents, prompt: str) -> VisualLatents:
        messages = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': prompt}]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_token = self.processor.image_token
        if text.count(image_token) != 1:
            raise ValueError('Native task template must contain exactly one image placeholder')
        text = text.replace(image_token, image_token * len(latents.pooled))
        tensors = dict(self.processor.tokenizer(text, return_tensors='pt'))
        tensors['image_grid_thw'] = latents.tensors['image_grid_thw']
        tensors['mm_token_type_ids'] = (tensors['input_ids'] == self.model.config.image_token_id).long()
        signature = hashlib.sha256(prompt.encode()).hexdigest()
        self.allowed_prompt_hashes.add(signature)
        return VisualLatents(tensors, latents.pooled, latents.deepstack, latents.revision,
            latents.image_hash, signature, latents.spatial_merge_size)

    def refine_relations(self, latents: VisualLatents, inventory: SceneGraph, **kwargs) -> tuple[SceneGraph, dict]:
        nodes = [{'id': n.id, 'label': n.label, 'attributes': n.attributes} for n in inventory.nodes]
        prompt = '''Use the image and the EXACT physical-object inventory below. Infer only clear visible directed relationships. Return only JSON {"edges":[{"source":"existing id","predicate":"relation","target":"different existing id"}]}.
Before using a reference, check its actual object category and visible properties. Do not substitute some arbitrary listed object for a missing wall, floor or support. Prefer clear spatial facts: "left of", "right of", "above", "below", "inside", "next to". "on" requires visible support/contact, not merely being in the same room. "holding", "wearing" or "part of" require clear visual evidence. Do not infer that every object supports another, that all desk items belong to a desk, or that a chain of listed IDs is a spatial relationship. Do not use vague "has". Multiple predicates per ordered pair are allowed. Objects without a clear relation stay isolated. Missing edges are unannotated, not negatives. Output compact JSON, no prose.\nINVENTORY:\n''' + json.dumps(nodes)
        proposal_schema = {'type': 'object', 'properties': {'edges': {'type': 'array',
            'items': edge_schema([n.id for n in inventory.nodes])}}, 'required': ['edges'], 'additionalProperties': False}
        text, _ = self.generate_text(self.retask(latents, prompt), output_schema=proposal_schema, **kwargs)
        value = json.loads(strip_json_fence(text))
        if set(value) != {'edges'}:
            raise ValueError('Relation proposal must contain exactly edges')
        draft = parse_graph_json(json.dumps({'nodes': nodes, 'edges': value['edges']}))
        labels = {n.id: {'category': n.label, 'properties': n.attributes} for n in draft.nodes}
        candidates = [{'index': i, 'subject': labels[e.source], 'predicate': e.predicate,
            'object': labels[e.target], 'subject_reference': e.source, 'object_reference': e.target}
            for i, e in enumerate(draft.edges)]
        audit_prompt = '''Visually verify each proposed relation below against the image. Return only JSON {"accepted_edges":[indices]} for relations positively supported by visible evidence. Reference IDs are addresses only; use the object categories/properties to check the endpoints. Reject inferred support/contact when not visible; distinguish being beside, above, attached to, and resting on something. Do not assume an object is on a table merely because it is near it. Do not add any objects, relations, explanations or negative assertions.\nCANDIDATE RELATIONS:\n''' + json.dumps(candidates)
        audit_schema = {'type': 'object', 'properties': {'accepted_edges': {'type': 'array',
            'items': {'type': 'integer', 'minimum': 0, 'maximum': max(0, len(draft.edges) - 1)}}},
            'required': ['accepted_edges'], 'additionalProperties': False}
        audit_text, _ = self.generate_text(self.retask(latents, audit_prompt), output_schema=audit_schema, **kwargs)
        decision = json.loads(strip_json_fence(audit_text))
        if set(decision) != {'accepted_edges'} or not isinstance(decision['accepted_edges'], list):
            raise ValueError('Relation review must return accepted_edges only')
        accepted = decision['accepted_edges']
        if any(type(i) is not int or not 0 <= i < len(draft.edges) for i in accepted) or len(accepted) != len(set(accepted)):
            raise ValueError('Relation review references invalid/duplicate candidate indices')
        graph = draft.model_copy(update={'edges': [draft.edges[i] for i in sorted(accepted)]})
        return graph, {'proposal_raw_text': text, 'proposed_graph': draft.model_dump(),
            'review_raw_text': audit_text, 'accepted_edges': accepted,
            'scope': 'Same frozen visual embeddings; generated inventory retained in full. Review removes unsupported proposed positives only, never creates absence labels. Self-review is not independent ground truth.'}

    @torch.inference_mode()
    def describe_vectors(self, texts: list[str], token_budget: int = 4096) -> Tensor:
        tokenizer = self.processor.tokenizer
        encoded = []
        for text in texts:
            message = [{'role': 'user', 'content': 'Represent this graph-derived visible-object description for image reconstruction. Preserve which relations belong to the SAME object.\n' + text}]
            rendered = self.processor.apply_chat_template(message, add_generation_prompt=True, tokenize=False)
            encoded.append(tokenizer.encode(rendered, add_special_tokens=False))
        if any(len(ids) > self.model.config.text_config.max_position_embeddings for ids in encoded):
            raise ValueError('A complete graph description exceeds native context; do not truncate its facts')
        vectors, offset = [], 0
        while offset < len(encoded):
            stop = offset + 1
            maximum = len(encoded[offset])
            while stop < len(encoded) and max(maximum, len(encoded[stop])) * (stop - offset + 1) <= token_budget:
                maximum = max(maximum, len(encoded[stop]));stop += 1
            group = encoded[offset:stop]
            ids = torch.tensor([values + [tokenizer.pad_token_id] * (maximum - len(values)) for values in group], device=self.device)
            mask = torch.tensor([[1] * len(values) + [0] * (maximum - len(values)) for values in group], device=self.device)
            with adapters_enabled(self.model, False):
                output = self.model.model.language_model(input_ids=ids, attention_mask=mask, use_cache=False)
            rows = torch.arange(len(group), device=self.device)
            lengths = torch.tensor([len(values) - 1 for values in group], device=self.device)
            vectors.append(F.normalize(output.last_hidden_state[rows, lengths].float(), dim=-1).cpu())
            offset = stop
        return torch.cat(vectors)


class GraphContextFeatures:
    def __init__(self, language_model: LatentGraphLM, cache_path: Path):
        self.language_model, self.path = language_model, cache_path
        self.identity = {'revision': language_model.revision, 'encoder': 'same_object_neighborhood_text_v1'}
        self.values: dict[str, Tensor] = {}
        if self.path.exists():
            data = torch.load(self.path, weights_only=True, map_location='cpu')
            if data['identity'] != self.identity:
                raise ValueError('Graph-only context cache revision/encoding differs')
            self.values = dict(zip(data['texts'], data['vectors']))

    def cache(self, graphs: list[SceneGraph], mode: str) -> None:
        missing = sorted({text for graph in graphs for text in graph_descriptions(graph, mode)} - self.values.keys())
        for start in range(0, len(missing), 128):
            group = missing[start:start + 128]
            for text, value in zip(group, self.language_model.describe_vectors(group)):
                self.values[text] = value.half()

    def __call__(self, graph: SceneGraph, mode: str = 'neighborhoods') -> Tensor:
        self.cache([graph], mode)
        rows = torch.stack([self.values[text].double() for text in graph_descriptions(graph, mode)])
        counts = torch.tensor([len(graph.nodes), 0 if mode == 'objects' else len(graph.edges)], dtype=torch.float64).log1p()
        return torch.cat([rows.mean(0), rows.square().mean(0), counts]).float()

    def save(self) -> None:
        if not self.values:
            return
        texts = sorted(self.values)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix('.tmp')
        torch.save({'identity': self.identity, 'texts': texts, 'vectors': torch.stack([self.values[t] for t in texts])}, temporary)
        temporary.replace(self.path)


class GraphContextReadout(nn.Module):
    def __init__(self, feature_dim: int, target_dim: int = 1152):
        super().__init__()
        self.register_buffer('mean', torch.zeros(feature_dim))
        self.register_buffer('scale', torch.ones(feature_dim))
        self.readout = nn.Linear(feature_dim, target_dim)

    def forward(self, graph: SceneGraph, encoder: GraphContextFeatures, mode: str = 'neighborhoods') -> Tensor:
        features = encoder(graph, mode).to(self.mean.device)
        return self.readout((features - self.mean) / self.scale)

    @torch.no_grad()
    def fit_ridge(self, features: Tensor, targets: Tensor, ridge: float) -> None:
        if ridge <= 0 or len(features) != len(targets):
            raise ValueError('Graph readout requires aligned training-only features/targets and positive ridge')
        features, targets = features.to(self.mean.device), targets.to(self.mean.device)
        self.mean.copy_(features.mean(0))
        self.scale.copy_(features.std(0, unbiased=False).clamp_min(.02))
        x = (features - self.mean) / self.scale
        center = targets.mean(0)
        gram = x @ x.T
        gram.diagonal().add_(ridge * len(features))
        coefficients = torch.linalg.solve(gram, targets - center)
        self.readout.weight.copy_((x.T @ coefficients).T)
        self.readout.bias.copy_(center)
