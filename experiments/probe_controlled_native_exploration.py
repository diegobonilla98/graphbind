"""Audit whether the free native parser samples useful role alternatives under the same graph grammar."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
import time

import torch

from experiments.calibrate_relational_target import OUTPUT, SEED, SOURCE
from experiments.prepare_relational_compositions import DESTINATION as CACHE
from experiments.train_relational_residual import SETTINGS, load_model
from graphbind.graph_canonical import canonical_graph_json
from graphbind.image_data import atomic_json
from graphbind.latent_graph_lm import GraphSampleError
from graphbind.relational_autoencoder import load_reset_checkpoint
from graphbind.relational_evaluation import feature_for
from graphbind.schema import SceneGraph

OUT = OUTPUT/'controlled_native_exploration'
PARSER = OUTPUT/'controlled_indexed_parser_readiness/epoch_3.pt'
TEMPERATURES = (.7, 1.5, 2.5)
DRAWS = 3
TOKEN_CAP = 192
SECONDS = 245


def locked_rows():
    source = json.loads((CACHE/'manifest.json').read_text())['splits']
    selected = {}
    for split in ('train','unseen_codes'):
        groups = defaultdict(list)
        for row in source[split]:
            groups[row['source_group']].append(row)
        cases = sorted(groups,key=lambda key:sha256(f'{SEED}:native-exploration:{key}'.encode()).digest())[:2]
        selected[split] = [row for family in cases for row in sorted(groups[family],key=lambda row:row['variant'])]
    return selected


def score_group(model, split, rows, temperature, seed, deadline):
    references = {(r['source_group'],r['variant']):canonical_graph_json(SceneGraph.model_validate(r['graph'])) for r in rows}
    attempts = []
    for row in rows:
        correct = references[row['source_group'],row['variant']]
        foil = references[row['source_group'],1-row['variant']]
        record = feature_for(row,CACHE,model.contract)
        for index in range(DRAWS):
            if time.monotonic()>=deadline:
                return attempts
            torch.manual_seed(seed)
            seed += 1
            case = {'split':split,'id':row['id'],'family':row['source_group'],'temperature':temperature,'draw':index,'seed':seed-1}
            try:
                graph,trace = model.generate_graph(record,'spatial',sample=True,temperature=temperature,token_budget=TOKEN_CAP)
                code = canonical_graph_json(graph)
                case.update(status=('correct' if code==correct else 'pure_holding_swap' if code==foil else 'other_complete'),
                            graph=code,tokens=len(trace.tokens))
            except (GraphSampleError,ValueError,TypeError) as error:
                state = model.controller.last_generation
                case.update(status='failed',error=str(error),raw_prefix=state.get('text'),tokens=len(state.get('tokens',[])))
            attempts.append(case)
    return attempts


@torch.inference_mode()
def run():
    OUT.mkdir(exist_ok=False)
    started = time.monotonic()
    selected = locked_rows()
    atomic_json(OUT/'protocol.json',{'seed':SEED,'cap':TOKEN_CAP,'draws_per_temperature':DRAWS,'temperatures':TEMPERATURES,
        'selected':{s:[r['id'] for r in rows] for s,rows in selected.items()},'indexed_checkpoint':str(PARSER),
        'scope':'Use the existing supervised native indexed parser with no weight update, no supplied graph prefixes '
                'and no candidate restriction. Replay original controlled TRAIN and unseen composition inputs. '
                'A pure swap must be canonically identical to the reference with only the holding actor changed.'})
    model = load_model(json.loads(SETTINGS.read_text()),SOURCE/'supervised_initialization.pt')
    model.use_indexed_parser()
    load_reset_checkpoint(PARSER,model,restore_rng=False)
    model.eval()
    output,overall = [],{}
    for i,temperature in enumerate(TEMPERATURES):
        for j,(split,rows) in enumerate(selected.items()):
            group = score_group(model,split,rows,temperature,SEED+100*i+20*j,started+SECONDS)
            output.extend(group)
            atomic_json(OUT/'attempts.json',output)
            by_record = defaultdict(set)
            for row in group:
                if row.get('graph'):
                    by_record[row['id']].add(row['graph'])
            overall[f'{temperature}:{split}'] = {'statuses':dict(Counter(r['status'] for r in group)),
                'scheduled':DRAWS*len(rows),'attempted':len(group),'records_with_distinct_complete_graphs':sum(
                len(x)>1 for x in by_record.values())}
    result = {'records':overall,'attempted':len(output),'scheduled':len(TEMPERATURES)*DRAWS*sum(map(len,selected.values())),
              'seconds':time.monotonic()-started}
    atomic_json(OUT/'result.json',result)
    return result


if __name__=='__main__':
    torch.set_num_threads(8)
    print(json.dumps(run(),indent=2))
