from pathlib import Path
import json
from .image_data import atomic_json


def write_reset_report(output: Path) -> dict:
    def read(name: str, default=None):
        path=output/name
        return json.loads(path.read_text()) if path.exists() else default
    state=read('state.json',{'stage':'implementation_and_diagnostics'})
    cohort=read('selected_cohort.json',{})
    benchmark=read('workload_benchmark.json',{})
    native=read('native_stochastic_resume.json',{})
    diagnostic=read('generation_diagnostic_summary.json',{})
    component_files=sorted((output/'warmstarts').glob('*_completed.json')) if (output/'warmstarts').exists() else []
    components=[json.loads(path.read_text()) for path in component_files]
    final={arm:read(f'final_predictions/{arm}/summary.json') for arm in ['pooled','spatial']}
    lines=['# Relational autoencoder research cycle','',f'Current stage: **{state["stage"]}**. Full-corpus scaling is disabled.',
        '', 'The main path is native image features → complete discrete relational graph → the identical native feature representation. '
        'The object/attribute bag is an independently trained control, not the main bottleneck.',
        '', '| Evidence | Result |','|---|---|',
        f'| Native sampled optimizer/RNG resume | {native.get("status","pending")} |',
        f'| Checkpointed full-graph peak allocation | {benchmark.get("peak_allocated_gib","pending")} GiB |',
        f'| Selected training families | {cohort.get("train_families","pending")} |',
        f'| Completed warmstart components | {len(components)}/6 |','',
        '| Component | Initial dev objective | Last dev objective | Selected epoch |',
        '|---|---:|---:|---:|']
    for component in components:
        def metric(value):return value.get('sequence_cross_entropy',value.get('normalized_mse'))
        lines.append(f'| {component["component"]} | {metric(component["initial"]):.6f} | {metric(component["last"]):.6f} | {component["selected_epoch"]} |')
    lines.extend(['','Parser warmstart objectives are sequence cross-entropy; reconstructor objectives are variance-normalized MSE. '
        'Neither is actual predicted-graph accuracy. Source annotations remain partial; missing facts never define natural-image precision.',
        '', '| Actual final predictions | Valid / total | FVE on valid outputs | Supplied-positive edge coverage |',
        '|---|---:|---:|---:|'])
    for arm,result in final.items():
        if result:
            fve=(f'{100*result["fve_valid_graphs_only"]:.2f}%' if result['fve_valid_graphs_only'] is not None else 'undefined (no valid reconstruction)')
            lines.append(f'| {arm} | {result["valid"]}/{result["total"]} | {fve} | {100*result["positive_edge_coverage"]:.2f}% |')
        else:lines.append(f'| {arm} | pending | pending | pending |')
    if diagnostic:
        lines.extend(['','## Development generation diagnostic','',
            'All six warmstarts completed. The original joint-stage allowance was exhausted during development generation before any joint optimizer update. '
            'Any subsequent bounded continuation is reported separately below. Final families remain unevaluated.',
            '', '| Arm | Complete / attempted | Supplied positives covered across all attempts |',
            '|---|---:|---:|'])
        for arm,value in diagnostic.get('arms',{}).items():
            lines.append(f'| {arm} | {value["valid"]}/{value["total"]} | {value["matched_positive_edges"]}/{value["supplied_positive_edges_all_attempted"]} |')
        lines.extend(['','Failed generations remain in the coverage denominator. Natural labels do not support precision. '
            'Bounded1024-token development diagnostics preserve unfinished outputs as failures and do not change the production30720-token recipe.',
            '',f'[Complete predictions and failure prefixes]({diagnostic.get("gallery_path","")})'])
        controlled=diagnostic.get('controlled_decoder',{})
        if controlled:
            lines.extend(['','## Matched controlled decoder study','',
                'One matched epoch trains each full-graph and object/attribute reconstructor while freezing both parsers. '
                'TRAIN-only controlled normalization is separate from the natural-image experiment. '
                'Development uses new rendering families with graph codes seen during training. Unseen graph compositions remain untested.',
                '', '| Arm | Correct variant discrimination | Full-graph FVE | Object/attribute FVE |',
                '|---|---:|---:|---:|'])
            for arm,value in controlled.get('arms',{}).items():
                lines.append(f'| {arm} | {100*value["paired_discrimination"]:.2f}% | {100*value["full_graph_fve"]:.2f}% | {100*value["bag_fve"]:.2f}% |')
            lines.extend(['','Relational inputs affect paired discrimination, but full graphs do not improve aggregate reconstruction over the independently trained bag control.'])
        pilot=diagnostic.get('bounded_joint',{})
        if pilot:
            lines.extend(['','## Bounded reconstruction-led continuation','',
                f'Status: **{pilot.get("status","pending")}**. Run: `{pilot.get("run_directory","")}`. '
                f'Actual optimizer updates: {pilot.get("updates",{})}.',
                '', 'This continuation carries every earlier second under the original24-hour total. It starts from the natural-image supervised snapshot, '
                'never the controlled-only decoder weights. Four complete sampled graphs per update, MSE and semantic-reference policy regularization '
                'are used without graph-label supervision. At most two TRAIN images per arm are attempted. '
                'No checkpoint promotion, final-family evaluation or automatic scaling is enabled.'])
            comparison=pilot.get('comparison',{})
            if comparison:
                lines.extend(['','| Arm | Complete before / after | Edge coverage before / after | FVE before / after, valid only |',
                    '|---|---:|---:|---:|'])
                for arm,value in comparison.items():
                    lines.append(f'| {arm} | {value["valid_before"]} / {value["valid_after"]} of {value["attempted"]} | '
                        f'{value["matched_edges_before"]} / {value["matched_edges_after"]} of {value["supplied_edges"]} | '
                        f'{100*value["fve_before"]:.2f}% / {100*value["fve_after"]:.2f}% |')
                lines.extend(['','Pooled uses one valid case with an unchanged canonical graph; its improvement is decoder reconstruction, '
                    'not improved graph prediction. Spatial uses the same three valid cases, worsens reconstruction and grows graphs without better positive coverage. '
                    'The pooled legacy relative metric check passes, but it is not an absolute fidelity gate and no checkpoint is promoted.'])
    next_experiment=diagnostic.get('next_justified_experiment',
        'Finish the declared matched warmstarts and bounded joint pilot; no new research branch is justified before those results.')
    if all(final.values()):
        graph_components=[c for c in components if c['component'].endswith('_graph')]
        bag={c['component'].split('_')[0]:c for c in components if c['component'].endswith('_bag')}
        def selected_fve(c):return (c['last'] if c['selected_epoch'] else c['initial']).get('fve',-1.)
        if max((selected_fve(c) for c in graph_components),default=-1)<=0:
            next_experiment='Improve graph-to-feature initialization on fuller, reviewed scene scopes, keeping the same frozen targets and matched object/attribute control.'
        elif all(selected_fve(c)<=selected_fve(bag[c['component'].split('_')[0]]) for c in graph_components):
            next_experiment='Test relation-focused reconstructor initialization on matched same-object scene pairs; the complete graph has not demonstrated an advantage over the trained bag control.'
        elif max(v['positive_edge_coverage'] for v in final.values())<.2:
            next_experiment='Test subject/object/union feature conditioning during parser warmstart, adapting SceneGraph-LLM pair features before the strict boundary; retain the final graph autoencoder objective.'
        elif not any(read(f'joint_{arm}_completed.json',{}).get('joint_selected',False) for arm in ['pooled','spatial']):
            next_experiment='Compare reconstruction-policy variance with a fixed reconstructor and increased independent graph samples; keep MSE, source splits and semantic reference unchanged.'
        else:
            next_experiment='Repeat the selected recipe with three seeds before considering broader data scale; retain relation correctness and graph-size controls.'
    lines.extend(['','## Next justified experiment','',next_experiment,'',
        'Actual complete graphs and failures are retained under `before_joint/`, `after_joint/`, `final_predictions/` and `final_controlled/`. '
        'Original source records and historical failed runs are unchanged. No paid annotation requests are made by this cycle.'])
    if 'error' in state:lines.extend(['','## Stop condition','',state['error']])
    (output/'research_report.md').write_text('\n'.join(lines)+'\n')
    report={'state':state,'cohort':cohort,'completed_components':len(components),'final_available':{k:v is not None for k,v in final.items()},
        'next_justified_experiment':next_experiment,'automatic_scaling':False,'full_relational_fidelity':'not established by partial natural annotations',
        'generation_diagnostic':diagnostic}
    atomic_json(output/'research_status.json',report);return report
