from pathlib import Path
import json
import statistics
from graphbind.graph_completion import CompletedGraph
from graphbind.image_data import atomic_json
from graphbind.region_completion import RegionCompletion, constrain_aliases, validate_region_batch
from graphbind.discovery import DiscoveredRegion
from graphbind.vlm_comparison import scene_identity_checks,score_crop_labels,score_facts


ROOT=Path(__file__).resolve().parents[1]
DIRECTORY=ROOT/'runs/vlm_comparison_20261102'
MODELS=['luna','qwen3_vl_2b','gemma4_12b','gemma4_transformers','qwen36_35b_a3b']


def analyze():
    gold=json.loads((ROOT/'configs/vlm_comparison_facts.json').read_text())['images']
    crop_gold=json.loads((ROOT/'configs/vlm_comparison_crop_gold.json').read_text())['images']
    models=[]
    for name in MODELS:
        directory=DIRECTORY/name
        summary=directory/'summary.json'
        results=[]
        for image_id in gold:
            row={'image_id':image_id}
            for kind in ['facts','scene','crops']:
                path=directory/f'{image_id}_{kind}.json'
                if not path.exists():continue
                raw=json.loads(path.read_text());parsed=raw.get('parsed') or {}
                score={'error':raw.get('error')}
                if kind=='facts':score.update(score_facts(parsed,gold[image_id]))
                if kind=='scene':score.update(scene_identity_checks(parsed,image_id))
                if kind=='crops':
                    selection=json.loads((DIRECTORY/'selection'/f'{image_id}.json').read_text())['selected_regions']
                    score.update(score_crop_labels(parsed,crop_gold[image_id],[r['id'] for r in selection]))
                    if parsed:
                        try:
                            anchors=CompletedGraph.model_validate(json.loads((DIRECTORY/'anchors'/f'{image_id}.json').read_text())['annotation'])
                            regions=[DiscoveredRegion.model_validate(r) for r in selection]
                            batch=RegionCompletion.model_validate(parsed)
                            batch,rejected=constrain_aliases(batch,regions,anchors)
                            validate_region_batch(batch,regions,anchors)
                            score.update(production_validation=True,declined_aliases=len(rejected))
                        except ValueError as error:
                            score.update(production_validation=False,validation_error=str(error))
                row[kind]=score
            results.append(row)
        data=json.loads(summary.read_text()) if summary.exists() else {}
        groups={}
        if name=='luna':
            for kind in ['facts','scene','crops']:
                path=directory/f'{kind}_batch.json'
                if path.exists():groups[kind]=json.loads(path.read_text())
        else:
            progress=directory/'progress.json'
            if not data and progress.exists():data=json.loads(progress.read_text())
            groups={g['kind']:g for g in data.get('groups',[])}
        timing={}
        for kind,g in groups.items():
            rows=g['rows'];latencies=[]
            for r in rows:
                if name=='luna':
                    if not r.get('cache_hit'):latencies.append(r.get('end_to_end_seconds',0))
                elif r.get('metrics'):
                    m=r['metrics'];latencies.append(m['first_token_latency']+m['last_token_ts']-m['first_token_ts'])
            timing[kind]={'batch_seconds':g['seconds'],'requests_per_second':5/g['seconds'],
                'median_request_seconds':statistics.median(latencies) if latencies else None,
                'median_ttft_seconds':statistics.median(r['ttft_seconds'] for r in rows if r.get('ttft_seconds') is not None) if any(r.get('ttft_seconds') is not None for r in rows) else None,
                'median_decode_tokens_per_second':statistics.median(r['decode_tokens_per_second'] for r in rows if r.get('decode_tokens_per_second') is not None) if any(r.get('decode_tokens_per_second') is not None for r in rows) else None}
        models.append({'model':name,'completed':summary.exists(),'facts_correct':sum(r.get('facts',{}).get('correct',0) for r in results) if any('facts' in r for r in results) else None,
            'facts_total':50,'crop_labels_correct':sum(r.get('crops',{}).get('correct',0) for r in results),'crop_labels_total':40,
            'valid_scene_outputs':sum('scene' in r and r['scene'].get('error') is None and r['scene']['nodes']>0 for r in results),
            'usable_anchor_outputs':sum('scene' in r and r['scene'].get('error') is None and r['scene']['nodes']>0 and r['scene']['anchor_protocol'] for r in results),
            'valid_crop_batches':sum(r.get('crops',{}).get('production_validation',False) for r in results),
            'timing':timing,'loading_seconds':data.get('loading_seconds'),'memory':data.get('memory'),'images':results})
    report={'scope':'Five development images; matched bounded scene/crop screening, 50 assistant-authored visual facts and 40 coarse category checks. Crop task shares Luna anchors. Not held-out accuracy or complete 600-region/image pipeline throughput.', 'models':models}
    atomic_json(DIRECTORY/'comparison.json',report)
    for row in models:
        print(row['model'],'facts',row['facts_correct'],'/50','labels',row['crop_labels_correct'],'/40','valid scenes',row['valid_scene_outputs'],'crop batches',row['valid_crop_batches'], 'timing',row['timing'])
    return report


if __name__=='__main__':
    analyze()
