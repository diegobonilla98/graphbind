from pathlib import Path
import json
from PIL import Image
import torch
import torch.nn.functional as F
from graphbind.backbones import SigLIP2Backbone
from graphbind.concept_autoencoder import load_concept_autoencoder
from graphbind.config import ModelConfig
from graphbind.image_data import atomic_json, image_sha256
from graphbind.schema import SceneGraph

CONFIG = Path(__file__).resolve().parents[1] / 'configs/concept_autoencoder_pilot.json'


@torch.inference_mode()
def check(settings: dict) -> dict:
    torch.set_num_threads(settings['cpu_threads'])
    output = Path(settings['output_dir'])
    preview_settings = json.loads(CONFIG.with_name('latent_graph_lm_pilot.json').read_text())
    preview = Path(preview_settings['output_dir'])
    source = json.loads((preview / 'gqa_2378692_correct.json').read_text())
    path = Path(source['image_path'])
    model, checkpoint = load_concept_autoencoder(output / 'best.pt', 'cuda')
    backbone = SigLIP2Backbone(ModelConfig(backbone='siglip2', backbone_tuning='frozen',
        backbone_revision=checkpoint['target_contract']['revision'])).cuda().eval()
    with Image.open(path) as picture:
        inputs = {k:v.cuda() for k,v in backbone.prepare_images([picture.convert('RGB')]).items()}
    caption = 'A clock and signs on the wall of a restaurant.'
    text_inputs = {k:v.cuda() for k,v in backbone.prepare_text([caption]).items()}
    with torch.autocast('cuda', dtype=torch.bfloat16):
        image = F.normalize(backbone.image(inputs).pooled.float(), dim=-1)
        text = backbone.text(text_inputs).pooled.float()
    if not torch.isfinite(image).all() or not torch.isfinite(text).all():
        raise FloatingPointError('Default pretrained adapter produced nonfinite real-image/caption features')
    symbols = model.choose(model.scores(image), False)
    graph = model.graph(symbols[0].cpu())
    reconstruction = model.reconstruct_graph(SceneGraph.model_validate_json(graph.model_dump_json()))
    error = float((reconstruction - model.decode_symbols(symbols)[0]).abs().max())
    if error != 0:
        raise ValueError('Native real-image concept graph differs across JSON serialization')
    result = {'image_sha256':image_sha256(path), 'image_shape':list(image.shape), 'text_shape':list(text.shape),
        'backbone_id':backbone.config.backbone_id, 'resolved_revision':backbone.resolved_revision,
        'caption':caption, 'same_input_target':True, 'json_fast_path_max_abs':error,
        'prediction':graph.model_dump(), 'reconstruction_mse':float((reconstruction-image[0]).square().mean()),
        'scope':'One real registered development image and caption through the actual default frozen pretrained adapter. Integration check, not another benchmark or a relational-fidelity result.'}
    atomic_json(output / 'real_image_validation.json', result)
    print(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    check(json.loads(CONFIG.read_text()))
