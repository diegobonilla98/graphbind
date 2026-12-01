"""Separate the effect of stopping at a supplied count from detecting the right objects."""
from copy import deepcopy
from hashlib import sha256
from importlib.metadata import version
import json
import os
import time

import torch
from torch.nn.functional import normalize
from transformers import AutoTokenizer

from experiments.calibrate_relational_target import OUTPUT, SOURCE
from experiments.prepare_natural_relational_readiness import DESTINATION as COHORT
from experiments.probe_psg_spatial_factors import ALPHAS, weights
from experiments.train_natural_readiness_parser import ARM, DESTINATION as PARSERS, TOKEN_BUDGET, role_evidence
from experiments.train_relational_residual import SETTINGS
from graphbind.image_data import atomic_json
from graphbind.indexed_graph import IndexedGraphFormat, indexed_graph_json
from graphbind.json_grammar import JSONGrammar
from graphbind.latent_graph_lm import GraphSampleError, LatentGraphLM
from graphbind.relational_autoencoder import RelationalFeatureAutoencoder, load_reset_checkpoint, relational_schema
from graphbind.relational_data import reset_vocabulary
from graphbind.relational_evaluation import feature_for
from graphbind.relational_features import NativeFeatureContract
from graphbind.relational_training import memory_guard
from graphbind.schema import SceneGraph
from graphbind.symbolic_audit import symbolic_alignment

DESTINATION = OUTPUT/'natural_inventory_count'


def fixed_count_schema(schema: dict, count: int) -> dict:
    if type(count) is not int or count < 1:
        raise ValueError('This scoped inventory count must be a positive integer')
    if version('lm-format-enforcer')!='0.11.3':
        raise ValueError('Revalidate the indexed nested-array count rule for the installed grammar version')
    bounded = deepcopy(schema)
    # The 0.11.3 parser counts nested array completions and the commas between them.
    parser_count = 2*count-1
    bounded['properties']['n'].update(minItems=parser_count,maxItems=parser_count)
    return bounded


def count_features(row: dict, contract: NativeFeatureContract) -> torch.Tensor:
    native = feature_for(row,SOURCE,contract).levels.float()
    return torch.stack((native.mean(1),native.std(1,correction=0))).flatten(0,1)


def count_readout(train: list[dict], dev: list[dict]) -> dict:
    native = NativeFeatureContract()
    count = torch.tensor([len(r['graph']['nodes']) for r in train],dtype=torch.float64)
    outcome = count.log1p()
    x = torch.stack([count_features(r,native) for r in train+dev])
    # Separate the mean and variation of each native level before comparing image vectors.
    x = normalize(x,dim=-1).flatten(1)
    kernel = (x @ x.T).double()
    fit = torch.arange(len(train))
    folds = torch.tensor([int.from_bytes(sha256(r['source_group'].encode()).digest()[:4],'big')%4 for r in train])
    pairs = [(fit[folds!=i],fit[folds==i]) for i in range(4)]
    estimate = lambda coef,ids:(coef@outcome[ids]).expm1().round().clamp(1,int(count.max()))
    mae = {alpha:sum((estimate(weights(kernel,tr,held,alpha),tr)-count[held]).abs().sum().item()
                     for tr,held in pairs)/len(fit) for alpha in ALPHAS}
    median_mae = sum((count[held]-count[tr].median()).abs().sum().item() for tr,held in pairs)/len(fit)
    alpha = min(mae,key=mae.get)
    pred = estimate(weights(kernel,fit,torch.arange(len(train),len(train)+len(dev)),alpha),fit)
    return {'predicted_counts':{row['id']:int(value) for row,value in zip(dev,pred)},
            'train_cv_mae':mae,'train_cv_median_mae':median_mae,'alpha':alpha,
            'training_scope':'384 source-bounded PSG count targets. Inputs are the frozen native feature means and spatial spreads.'}


def prepare() -> dict:
    DESTINATION.mkdir(parents=True,exist_ok=False)
    old_protocol = json.loads((PARSERS/'protocol.json').read_text())
    data = json.loads((COHORT/'manifest.json').read_text())
    by_id = {r['id']:r for split in ('train','development') for r in data[split]}
    train = [by_id[key] for key in old_protocol['train_ids']]
    baseline = {key:json.loads((PARSERS/'indexed'/'predictions'/f'{key.replace(":", "_")}.json').read_text())
                for key in old_protocol['random_development_ids']+old_protocol['reviewed_ids']}
    failed = [key for key in old_protocol['random_development_ids'] if baseline[key]['status']=='failed_graph']
    successes = [key for key in old_protocol['random_development_ids'] if baseline[key]['status']=='valid_complete_graph']
    review_failed = [key for key in old_protocol['reviewed_ids'] if baseline[key]['status']=='failed_graph']
    ids = [*failed[:4],*successes[:2],*review_failed[:2]]
    if len(ids)!=8 or len(set(ids))!=len(ids):
        raise ValueError('Expected a fixed eight-case mixed completion panel')
    dev = [by_id[key] for key in ids]
    if {r['source_group'] for r in train} & {r['source_group'] for r in dev}:
        raise ValueError('Count fit and assisted diagnostic share a family')
    atomic_json(DESTINATION/'protocol.json',dict(rows=dev, baseline_ids=ids, tokenizer_budget=TOKEN_BUDGET,
        panel='Prior indexed failures and matched successes, deliberately selected as a mechanism diagnostic',
        controls=('unrestricted archival indexed rollout','reference count only','image-predicted count only'),
        scale_allowed=False, final_families_used=False))
    fitted = count_readout(train,dev)
    atomic_json(DESTINATION/'count_readout.json',fitted)
    return prove_count_grammar()


def prove_count_grammar() -> dict:
    dev = json.loads((DESTINATION/'protocol.json').read_text())['rows']
    fitted = json.loads((DESTINATION/'count_readout.json').read_text())
    settings = json.loads(SETTINGS.read_text())
    tokenizer = AutoTokenizer.from_pretrained(settings['local_model_path'],local_files_only=True)
    format_schema = IndexedGraphFormat(relational_schema(reset_vocabulary(settings))).schema
    eos = tokenizer.eos_token_id
    guard = JSONGrammar(tokenizer,[eos])
    def accepts(text, count):
        tokens = [*tokenizer.encode(text,add_special_tokens=False),eos]
        mask = guard.prefix_function(fixed_count_schema(format_schema,count))
        prefix = [eos]
        for token in tokens:
            if token not in mask(0,torch.tensor(prefix)):
                return False
            prefix.append(token)
        return True
    proof = []
    for row in dev:
        ref = SceneGraph.model_validate(row['graph']).symbols_only()
        wire = indexed_graph_json(ref)
        count = len(ref.nodes)
        results = {'exact':accepts(wire,count), 'one_fewer':accepts(wire,count-1), 'one_more':accepts(wire,count+1)}
        if results!={'exact':True,'one_fewer':False,'one_more':False}:
            raise ValueError(f'Native inventory grammar accepts inconsistent count for {row["id"]}: {results}')
        proof.append(dict(id=row['id'],reference_count=count,predicted_count=fitted['predicted_counts'][row['id']],**results))
    result = {'status':'passed','library_version':version('lm-format-enforcer'),
              'parser_count_rule':'2 * physical_count - 1 for nonempty nested indexed rows in 0.11.3',
              'records':proof,'image_only_train_cv':fitted['train_cv_mae'],
              'median_train_cv_mae':fitted['train_cv_median_mae']}
    atomic_json(DESTINATION/'native_count_grammar.json',result)
    return result


def load_indexed_checkpoint(destination):
    settings = json.loads(SETTINGS.read_text())
    memory_guard(dict(settings,output_dir=str(destination)))
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)
    controller = LatentGraphLM(settings['model_id'],settings['revision'],
                               local_model_path=settings['local_model_path'],max_pixels=384**2)
    model = RelationalFeatureAutoencoder(controller,reset_vocabulary(settings),NativeFeatureContract(),
                                        settings['adapter_rank'],settings['context_limit'])
    model.use_indexed_parser()
    checkpoint = PARSERS/'indexed'/'epoch_1.pt'
    stage = load_reset_checkpoint(checkpoint,model,restore_rng=False)
    model.eval()
    return model,checkpoint,stage


@torch.no_grad()
def run() -> dict:
    if (DESTINATION/'result.json').exists():
        raise FileExistsError('Retain the earlier count intervention results')
    proof = json.loads((DESTINATION/'native_count_grammar.json').read_text())
    if proof['status']!='passed' or proof['library_version']!=version('lm-format-enforcer'):
        raise ValueError('Native count-constraint proof must pass before any rollout')
    rows = json.loads((DESTINATION/'protocol.json').read_text())['rows']
    model,checkpoint,stage = load_indexed_checkpoint(DESTINATION)
    controller = model.controller
    counts = {rec['id']:rec for rec in proof['records']}
    reviews = json.loads((OUTPUT/'reviewed_natural_roles'/'decisions.json').read_text())['reviews']['psg']
    source_schema = model.schema
    result = {'records':[], 'checkpoint':str(checkpoint), 'checkpoint_stage':stage,
              'scope':'No inventory labels or relations supplied by either count. The reference count arm is assisted. '
                      'Predicted count is fitted on disjoint source-scoped training families.'}
    for i,row in enumerate(rows):
        key = row['id']
        record = feature_for(row,SOURCE,model.contract)
        baseline = json.loads((PARSERS/'indexed'/'predictions'/f'{key.replace(":", "_")}.json').read_text())
        ref = SceneGraph.model_validate(row['graph']).symbols_only()
        arms = {'unrestricted':baseline}
        decoded = {}
        for arm in ('reference_count','predicted_count'):
            count = counts[key][arm]
            if count in decoded:
                arms[arm] = decoded[count]
                continue
            model.schema = fixed_count_schema(source_schema,count)
            def progress(step):
                atomic_json(DESTINATION/'state.json',dict(stage='rollout',completed_images=i,total=len(rows),
                    id=key,arm=arm,decode=step,prefix=controller.last_generation.get('text')))
            controller.progress_callback = progress
            try:
                graph,trace = model.generate_graph(record,ARM,False,token_budget=TOKEN_BUDGET)
            except (GraphSampleError,ValueError) as error:
                values = dict(status='failed_graph',error=str(error),raw_text=controller.last_generation.get('text'),
                              generated_tokens=len(controller.last_generation.get('tokens',[])))
            else:
                if len(graph.nodes)!=count:
                    raise RuntimeError(f'Native generator violated the verified inventory count for {key}')
                values = dict(status='valid_complete_graph',prediction=graph.model_dump(),generated_tokens=len(trace.tokens),
                              raw_text=controller.last_generation.get('text'),symbolic_audit=symbolic_alignment(graph,ref))
                if key in reviews and reviews[key]['decision']=='accepted':
                    values['reviewed_binding'] = role_evidence(graph,ref,reviews[key])
            values['forced_count'] = count
            decoded[count] = values
            arms[arm] = values
        result['records'].append(dict(id=key,family=row['source_group'],supplied_edges=len(ref.edges),
                                      supplied_nodes=len(ref.nodes),arms=arms))
        atomic_json(DESTINATION/'progress.json',result)
    result['summary'] = {}
    for arm in ('unrestricted','reference_count','predicted_count'):
        attempted = [r['arms'][arm] for r in result['records']]
        valid = [r for r in attempted if r['status']=='valid_complete_graph']
        result['summary'][arm] = dict(attempted=len(attempted),complete=len(valid),
            matched_positive_edges=sum(r['symbolic_audit']['counts']['matched_edges'] for r in valid),
            supplied_positive_edges=sum(r['supplied_edges'] for r in result['records']),
            matched_positive_nodes=sum(r['symbolic_audit']['counts']['matched_label_nodes'] for r in valid),
            supplied_positive_nodes=sum(r['supplied_nodes'] for r in result['records']),
            reviewed_original_supported=sum(r.get('reviewed_binding',{}).get('outcome')=='original_supported' for r in valid))
    atomic_json(DESTINATION/'result.json',result)
    atomic_json(DESTINATION/'state.json',{'stage':'completed'})
    return result


if __name__ == '__main__':
    print(json.dumps(run()['summary'],indent=2))
