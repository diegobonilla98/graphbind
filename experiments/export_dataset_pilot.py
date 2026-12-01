from pathlib import Path
import hashlib
import json
from graphbind.dataset_audit import audit_record
from graphbind.image_data import atomic_json


ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/'configs/dataset_pilot.json'


def export_pilot(config_path: Path=CONFIG) -> dict:
    settings=json.loads(config_path.read_text());output=ROOT/settings['output_dir']
    sources=json.loads((output/'samples.json').read_text())['images'];entries=[];dataset=[]
    for source in sources:
        path=output/settings['export_stage']/f"{source['id']}.json"
        if not path.exists():raise ValueError(f"Missing final annotation {source['id']}; complete/review every selected image before exporting")
        record=json.loads(path.read_text());audit=audit_record(record)
        if record['image_sha256']!=source['image_sha256']:
            raise ValueError('Export image does not match sampled content identity')
        entries.append({**source,'annotation_path':str(path.resolve()),
            'annotation_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
            'node_count':audit['nodes'],'edge_count':audit['edges'],'quality_flags':audit['conflicts'],
            'review_status':'unreviewed_by_human'})
        dataset.append({'id':source['id'],'image_path':source['image_path'],'source_group':source['source_group'],
            'usage':'development_only','review_status':'unreviewed_by_human','graph':record['graph'],
            'annotation_path':str(path.resolve())})
    manifest={'schema_version':1,'scope':'15-image development pilot; no train/evaluation split or human approval',
        'selection':json.loads((output/'samples.json').read_text())['selection'],
        'images':entries,'training_ready':False,'all_regions_preserved':True}
    atomic_json(output/'dataset_manifest.json',manifest)
    destination=output/'dataset.jsonl';temporary=destination.with_suffix('.tmp')
    temporary.write_text(''.join(json.dumps(row)+'\n' for row in dataset));temporary.replace(destination)
    return manifest


if __name__=='__main__':
    print(json.dumps({'exported':len(export_pilot()['images'])}))
