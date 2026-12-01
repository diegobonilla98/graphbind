"""Test a single frozen Qwen prefill activation on existing scoped graph panels."""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import time

from PIL import Image, ImageOps
import torch

from experiments.calibrate_relational_target import OUTPUT, SEED, SOURCE
from experiments.prepare_relational_compositions import DESTINATION as CONTROLLED
from experiments.prepare_scoped_role_readout import GRID, SITE
from experiments.probe_concordant_natural_roles import DESTINATION as CONCORDANT
from experiments.probe_controlled_scoped_role_readout import graph_view
from experiments.probe_scoped_role_readout import descriptors, measure, scoped_kernels
from experiments.probe_tile_sample_scaling import DESTINATION as NATURAL
from experiments.train_relational_residual import SETTINGS
from graphbind.graph_canonical import canonical_graph_json
from graphbind.image_data import atomic_json, image_sha256
from graphbind.latent_graph_lm import LatentGraphLM
from graphbind.relational_evaluation import family_interval, feature_for
from graphbind.relational_features import NativeFeatureContract, configure_reset_prompt
from graphbind.schema import SceneGraph

DESTINATION = OUTPUT / 'contextual_role_target'
PROMPT = 'Consider the visible people, their positions, and the objects they are holding or wearing.'
VIEWS = ('inventory', 'location', 'unbound_interaction', 'interaction')
TARGETS = ('contextual_prefill', 'native_final_mean', 'native_final_fixed_cell')


@dataclass
class Panel:
    name: str
    source: Path
    manifest: Path
    train: list[dict]
    transfer: list[dict]
    review: list[dict]
    foils: list[SceneGraph]
    predicates: list[str]
    paired: bool = False

    @property
    def rows(self):
        return self.train + self.transfer + self.review

    @property
    def role_positions(self):
        start = 0 if self.paired else len(self.transfer)
        return list(range(start, start + len(self.foils)))


def panels():
    manifest = CONTROLLED / 'manifest.json'
    splits = json.loads(manifest.read_text())['splits']
    train, held = ([r | {'graph':graph_view(r).model_dump()} for r in splits[k]]
                   for k in ('train','unseen_codes'))
    paired = {(r['source_group'],r['variant']):r['graph'] for r in held}
    yield Panel('controlled',CONTROLLED,manifest,train,held,[],[
        SceneGraph.model_validate(paired[r['source_group'],1-r['variant']]) for r in held],
        ['holding']*len(held),paired=True)

    manifest = NATURAL / 'protocol.json'
    data = json.loads(manifest.read_text())
    reviews = []
    for row, foil in zip(data['reviewed'],data['foils'],strict=True):
        changed = {tuple((e['source'],e['predicate'],e['target'])) for e in row['graph']['edges']} - {
            tuple((e['source'],e['predicate'],e['target'])) for e in foil['edges']}
        (_,predicate,_), = changed
        reviews.append(predicate)
    yield Panel('gqa',SOURCE,manifest,data['train'],data['transfer'],data['reviewed'],
                [SceneGraph.model_validate(g) for g in data['foils']],reviews)

    manifest = CONCORDANT / 'protocol.json'
    data = json.loads(manifest.read_text())['splits']
    decisions = json.loads((CONCORDANT/'visual_decisions.json').read_text())['reviews']
    candidates = {r['id']:r for r in json.loads((CONCORDANT/'review_candidates.json').read_text())}
    train, held, review = ([r | {'graph':r['agreed_graph']} for r in data[k]
                            if k!='review' or decisions[r['id']]['decision']=='accepted']
                           for k in ('train','transfer','review'))
    yield Panel('corroborated_psg',SOURCE,manifest,train,held,review,
                [SceneGraph.model_validate(candidates[r['id']]['agreed_wrong_graph']) for r in review],
                [candidates[r['id']]['predicate'] for r in review])


def graph_inputs(panel):
    n = len(panel.train)
    rows = panel.rows
    keys = [r['provenance']['image_sha256'] for r in rows]
    if len(set(keys))!=len(keys) or {r['source_group'] for r in rows[:n]} & {r['source_group'] for r in rows[n:]}:
        raise ValueError(f'{panel.name}: repeated bytes or train/held family overlap')
    graphs = [SceneGraph.model_validate_json(canonical_graph_json(SceneGraph.model_validate(r['graph']))) for r in rows]
    foils = [SceneGraph.model_validate_json(canonical_graph_json(g)) for g in panel.foils]
    for correct, foil in zip((graphs[n+i] for i in panel.role_positions),foils,strict=True):
        if (canonical_graph_json(correct)==canonical_graph_json(foil)
                or any(descriptors(correct,view)!=descriptors(foil,view) for view in VIEWS[:-1])):
            raise ValueError(f'{panel.name}: foil must change binding alone')
    return graphs, foils


def final_prefill(controller, record, prompt=PROMPT):
    latents = controller.retask(record.parser_latents('spatial'),prompt)
    inputs = {name:value.to(controller.device) for name,value in latents.tensors.items()}
    with controller.cached_vision(latents):
        hidden = controller.model.model(**inputs,pixel_values=torch.zeros(1,device=controller.device),
                                       use_cache=False,return_dict=True).last_hidden_state[0,-1]
    if controller.last_vision_cache_calls!=1 or hidden.shape!=(record.levels.shape[-1],):
        raise RuntimeError('Frozen prefill must return one native vector using the cached image exactly once')
    return hidden.float().cpu()


def verify_pixels(controller, record, path, contract, prompt=PROMPT):
    if image_sha256(path)!=record.image_sha256:
        raise ValueError('Raw comparison photo differs from the cache registration')
    with Image.open(path) as source:
        picture = ImageOps.pad(source.convert('RGB'),(contract.image_side,contract.image_side),
                               method=Image.Resampling.BICUBIC,color=(127,127,127))
    messages = [{'role':'user','content':[{'type':'image','image':picture},{'type':'text','text':prompt}]}]
    data = controller.processor.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,
                                                   return_dict=True,return_tensors='pt').to(controller.device)
    cached = controller.retask(record.parser_latents('spatial'),prompt)
    if any(not torch.equal(value.cpu(),cached.tensors[name]) for name,value in data.items() if name!='pixel_values'):
        raise ValueError('Raw and cached prefill inputs use different tokenization or visual positions')
    controller.model.model.rope_deltas = None
    direct = controller.model.model(**data,use_cache=False,return_dict=True).last_hidden_state[0,-1].float().cpu()
    from_cache = final_prefill(controller,record,prompt)
    if not torch.equal(from_cache,final_prefill(controller,record,prompt)):
        raise RuntimeError('Frozen prefill changes under identical cache replay')
    difference = direct-from_cache
    cosine = torch.nn.functional.cosine_similarity(direct,from_cache,dim=0).item()
    if cosine < .9999:
        raise RuntimeError(f'Frozen contextual target failed raw/cached cosine check ({cosine})')
    return {'image_sha256':record.image_sha256,'cosine':cosine,'max_abs_error':difference.abs().max().item(),
            'rmse':difference.square().mean().sqrt().item(),'exact':torch.equal(direct,from_cache)}


@torch.inference_mode()
def extract(panels, contract):
    settings = json.loads(SETTINGS.read_text())
    controller = LatentGraphLM(contract.model_id,contract.revision,max_pixels=contract.image_side**2,
                              local_model_path=settings['local_model_path'])
    configure_reset_prompt(controller)
    proofs = {}
    cache = {}
    for panel in panels:
        rows = panel.rows
        vectors = []
        for i,row in enumerate(rows):
            key = row['provenance']['image_sha256']
            proof_site = i==len(panel.train)
            if key not in cache or proof_site:
                record = feature_for(row,panel.source,contract)
                if proof_site:
                    path = (Path(row['image_path']) if panel.paired else SOURCE/'pixels'/Path(row['image_path']).name)
                    proofs[panel.name] = verify_pixels(controller,record,path,contract)
                    atomic_json(DESTINATION/'native_proofs.json',proofs)
                if key not in cache:
                    native = record.levels[0].float()
                    cache[key] = torch.stack((final_prefill(controller,record),native.mean(0),native[SITE[0]*GRID+SITE[1]]))
            vectors.append(cache[key])
            if i%16==0 or i+1==len(rows):
                atomic_json(DESTINATION/'state.json',{'stage':'extracting','panel':panel.name,'done':i+1,'total':len(rows)})
        torch.save({'ids':[r['id'] for r in rows],'targets':torch.stack(vectors)},DESTINATION/f'{panel.name}_vectors.pt')
    return proofs


def compare(panel, kernels):
    stored = torch.load(DESTINATION/f'{panel.name}_vectors.pt',weights_only=True,map_location='cpu')
    rows = panel.rows
    if stored['ids']!=[r['id'] for r in rows]:
        raise ValueError('Frozen activation cache order does not match the panel')
    result = {}
    n = len(panel.train)
    for name, raw in zip(TARGETS,stored['targets'].unbind(1),strict=True):
        atomic_json(DESTINATION/'state.json',{'stage':'fitting','panel':panel.name,'target':name})
        mean = raw[:n].mean(0)
        residual = raw - mean
        normalized = residual / residual[:n].square().mean().sqrt().clamp_min(1e-9)
        value = measure(normalized,rows,n,len(panel.transfer),kernels,
                        [{'predicate':p} for p in panel.predicates],panel.role_positions)
        gains = [r | {'gain':r['unbound_interaction_error']-r['interaction_error']}
                 for r in value['transfer_records']]
        value['bound_minus_unbound'] = family_interval(gains,'gain','baseline',SEED,10000)
        interaction = value['scopes']['interaction']
        if panel.paired:
            margins = {}
            for r in interaction['role_records']:
                margins[r['family']] = margins.get(r['family'],0.) + r['margin']
            value['paired_assignment'] = family_interval([
                {'family':family,'correct':.5 if abs(margin)<=1e-10 else float(margin>0),'total':1}
                for family,margin in margins.items()],'correct','total',SEED,10000)
        result[name] = value
    return result


def run():
    DESTINATION.mkdir(parents=True,exist_ok=False)
    started = time.monotonic()
    contract = NativeFeatureContract()
    work = list(panels())
    inputs = {panel.name:graph_inputs(panel) for panel in work}
    protocol = {'prompt':PROMPT,'native_feature_contract':contract.fingerprint(),'target_channels':contract.channels,
                'target_sites':list(TARGETS),'context_site':'last token of the fixed assistant prefill; no generated answer',
                'fixed_cell':SITE,'scopes':VIEWS,
                'rows':{p.name:{'train':[r['id'] for r in p.train],'transfer':[r['id'] for r in p.transfer],
                                'review':[r['id'] for r in p.review],
                                'manifest_sha256':sha256(p.manifest.read_bytes()).hexdigest()} for p in work},
                'scope':'Frozen target diagnostic on existing development panels. Graphs are supplied; no annotation enters '
                        'the image target prompt. Only the controlled images are actual matched role swaps.'}
    atomic_json(DESTINATION/'protocol.json',protocol)
    proofs = extract(work,contract)
    torch.cuda.empty_cache()
    output = {}
    for panel in work:
        graphs,foils = inputs[panel.name]
        kernels = scoped_kernels(graphs,foils,len(panel.train),scopes=VIEWS)
        output[panel.name] = compare(panel,kernels)
        atomic_json(DESTINATION/f'{panel.name}_result.json',output[panel.name])
    result = {'protocol':protocol,'proofs':proofs,'panels':output,'seconds':time.monotonic()-started}
    atomic_json(DESTINATION/'result.json',result)
    atomic_json(DESTINATION/'state.json',{'stage':'completed'})
    return result


if __name__=='__main__':
    torch.set_num_threads(8)
    result = run()
    print(json.dumps({panel:{target:{'fve':m['scopes']['interaction']['fve'],
        'vs_location':m['scopes']['interaction']['vs_location'],'vs_unbound':m['bound_minus_unbound'],
        'role_accuracy':m['scopes']['interaction']['role_accuracy']} for target,m in targets.items()}
        for panel,targets in result['panels'].items()},indent=2))
