"""Reconcile object and indexed parser predictions on the same controlled panels."""
import json
from statistics import median

from experiments.audit_parser_readout_cascade import run as audit_cascade
from experiments.calibrate_relational_target import OUTPUT, SEED
from graphbind.graph_canonical import canonical_graph_json
from graphbind.image_data import atomic_json
from graphbind.relational_evaluation import family_interval
from graphbind.schema import SceneGraph

OBJECT = OUTPUT/'controlled_parser_readiness'
INDEXED = OUTPUT/'controlled_indexed_parser_readiness'
PANEL_METRICS = ('complete','exact','inventory_exact','holding_exact','wearing_exact')


def compare() -> dict:
    protocols = [json.loads((p/'protocol.json').read_text()) for p in (OBJECT,INDEXED)]
    for key in ('epochs','token_budget','seed','train_ids','panels'):
        if protocols[0][key] != protocols[1][key]:
            raise ValueError(f'Parser comparison differs in {key}')
    results = [json.loads((p/'result.json').read_text()) for p in (OBJECT,INDEXED)]
    if results[0]['updates'] != results[1]['updates']:
        raise ValueError('Parser arms did not receive equal updates')
    panels = {}
    for split,ids in protocols[0]['panels'].items():
        streams = [json.loads((p/f'after_{split}_records.json').read_text()) for p in (OBJECT,INDEXED)]
        if any([r['id'] for r in stream] != ids for stream in streams):
            raise ValueError(f'Parser audit incomplete or out of order on {split}')
        pairs = []
        for a,b in zip(*streams):
            if a['family'] != b['family'] or a['reference'] != b['reference']:
                raise ValueError(f"Parser reference evidence differs on {a['id']}")
            exact_match = (a['complete'] and b['complete']
                           and canonical_graph_json(SceneGraph.model_validate(a['prediction']))
                           == canonical_graph_json(SceneGraph.model_validate(b['prediction'])))
            pairs.append(dict(id=a['id'],family=a['family'],total=1,same_graph=int(bool(exact_match)),
                              token_delta=b['output_tokens']-a['output_tokens'],
                              **{metric:b[metric]-a[metric] for metric in PANEL_METRICS}))
        panels[split] = {
            'cases':len(ids),
            'canonical_agreement':family_interval(pairs,'same_graph','total',SEED,10000),
            'indexed_minus_object':{m:family_interval(pairs,m,'total',SEED,10000)
                                    for m in (*PANEL_METRICS,'token_delta')},
            'format_stats':{name:{'median_output_tokens':median(r['output_tokens'] for r in rows),
                                  'total_output_tokens':sum(r['output_tokens'] for r in rows),
                                  **{m:sum(r[m] for r in rows) for m in PANEL_METRICS}}
                            for name,rows in zip(('object','indexed'),streams)},
            'records':pairs,
        }
    result = dict(panels=panels,updates_per_arm=results[0]['updates'],
                  scope='Actual greedy outputs with identical held-out panels and the same 640-token allowance. '
                        'Length includes failed attempts, and incomplete graphs contribute zero fidelity.')
    atomic_json(OUTPUT/'controlled_parser_format_comparison.json',result)
    audit_cascade(INDEXED)
    return result


if __name__=='__main__':
    print(json.dumps({k:{n:v for n,v in r.items() if n!='records'}
                      for k,r in compare()['panels'].items()},indent=2))
