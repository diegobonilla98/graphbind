"""Combine actual controlled parser outputs and earlier graph-only reconstruction evidence."""
import json
from pathlib import Path

from experiments.calibrate_relational_target import OUTPUT, SEED
from experiments.prepare_relational_compositions import DESTINATION as COMPOSITIONS
from graphbind.graph_canonical import canonical_graph_json
from graphbind.image_data import atomic_json
from graphbind.relational_evaluation import family_interval
from graphbind.schema import SceneGraph


def run(parser_directory: Path) -> dict:
    """Reuse decoder errors only when the emitted and supplied graphs are exactly equivalent."""
    protocol = json.loads((parser_directory/'protocol.json').read_text())
    parser_result = json.loads((parser_directory/'result.json').read_text())
    manifest = json.loads((COMPOSITIONS/'manifest.json').read_text())['splits']
    saved_decoders = {
        'local_factor': OUTPUT/'compositional_graph_factor_probe.json',
        'frozen_whole_graph': OUTPUT/'frozen_whole_graph_readout'/'result.json',
    }
    decoded = {name:json.loads(path.read_text())['development'] for name,path in saved_decoders.items()}
    if protocol['train_ids'] != [row['id'] for row in manifest['train']]:
        raise ValueError('Cascade parser train IDs differ from the fixed composition manifest')
    result = {}
    for split in ('seen_codes','unseen_codes'):
        targets = {row['id']:row for row in manifest[split]}
        saved_errors = {name:{row['id']:row for row in by_split[split]['records']}
                        for name,by_split in decoded.items()}
        attempts = json.loads((parser_directory/f'after_{split}_records.json').read_text())
        ids = [r['id'] for r in attempts]
        if ids != protocol['panels'][split] or len(ids) != len(set(ids)):
            raise ValueError('Cascade evidence requires the complete, fixed parser panel')
        exact_ids, unresolved = [], []
        for attempt in attempts:
            row = targets[attempt['id']]
            expected = canonical_graph_json(SceneGraph.model_validate(row['graph']))
            saved_reference = canonical_graph_json(SceneGraph.model_validate(attempt['reference']))
            if saved_reference != expected or attempt['family'] != row['source_group']:
                raise ValueError('Parser and decoder audits used different image or graph scopes')
            if not attempt['complete']:
                unresolved.append({'id':attempt['id'],'reason':'no complete generated graph'})
                continue
            generated = canonical_graph_json(SceneGraph.model_validate(attempt['prediction']))
            if generated != expected:
                unresolved.append({'id':attempt['id'],'reason':'different generated graph requires a fresh decode'})
                continue
            exact_ids.append(attempt['id'])
            if any(rows[attempt['id']]['family'] != row['source_group'] for rows in saved_errors.values()):
                raise ValueError('Cascade decoder and parser disagree on the image family')
        report = {'attempted':len(attempts), 'exact_generated_graphs':len(exact_ids),
                  'unresolved':unresolved, 'covered_records':exact_ids}
        if not unresolved:
            metrics = {}
            for name, rows in saved_errors.items():
                scores = [rows[key] for key in exact_ids]
                baseline = sum(r['baseline'] for r in scores)
                metrics[name] = {
                    'graph_fve':1-sum(r['graph_error'] for r in scores)/baseline,
                    'bag_fve':1-sum(r['bag_error'] for r in scores)/baseline,
                    'graph_minus_bag':family_interval(scores,'gain','baseline',SEED,10000),
                }
            report |= metrics['local_factor'] | {'whole_graph_readout':metrics['frozen_whole_graph']}
        result[split] = report
    result = dict(parser_updates=parser_result['updates'], development=result,
                  scope='Controlled cascade check. Actual free parser graphs compose with deterministic graph-only local and whole-graph '
                        'readouts through exact canonical equality, so archived decoder errors are reusable '
                        'for identical graph codes. Metrics for a panel require every attempted graph to match exactly. '
                        'This is not joint learning or a natural-image validation.')
    atomic_json(parser_directory/'cascade_audit.json',result)
    return result


if __name__ == '__main__':
    print(json.dumps(run(OUTPUT/'controlled_parser_readiness'),indent=2))
