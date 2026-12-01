from pathlib import Path
import json
from graphbind.annotation_client import RequestLedger, StructuredImageTeacher, TeacherModel
from graphbind.dataset_audit import audit_record
from graphbind.duplicate_audit import audit_duplicates, duplicate_candidates
from graphbind.image_data import atomic_json


ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/'configs/dataset_pilot.json'


def run_canonical_audit(config_path: Path=CONFIG) -> dict:
    settings=json.loads(config_path.read_text());output=ROOT/settings['output_dir']
    ledger=RequestLedger(ROOT/settings['ledger_path'],settings['max_calls'],settings['max_usd'],settings['requests_per_minute'])
    teacher=StructuredImageTeacher(TeacherModel(**settings['teacher']),ledger,ROOT/settings['cache_dir'],
        max_output_tokens=settings['max_output_tokens'],allow_paid_calls=settings['allow_paid_calls'],timeout=300)
    rows=[]
    for path in sorted((output/'finalized').glob('*.json')):
        before=output/'before_canonical_cleanup'/path.name
        if before.exists():record=json.loads(before.read_text())
        else:record=json.loads(path.read_text());atomic_json(before,record)
        pairs=duplicate_candidates(record,minimum_iou=.6,canonical_only=True)
        if pairs:
            result=audit_duplicates(record,teacher,output/'canonical_duplicate_crops'/f'{path.stem}.png',minimum_iou=.6,canonical_only=True)
            result['canonical_duplicate_audit']=result['duplicate_audit'];result['duplicate_audit']=record['duplicate_audit']
        else:result={**record,'canonical_duplicate_audit':{'merged_nodes':0,'candidates':[],'aliases':{}}}
        audit_record(result);atomic_json(path,result)
        row={'id':path.stem,'candidates':len(pairs),'merged':result['canonical_duplicate_audit']['merged_nodes']}
        rows.append(row);print(json.dumps(row),flush=True)
    report={'images':rows,'budget':ledger.summary()};atomic_json(output/'canonical_duplicate_audit.json',report);return report


if __name__=='__main__':
    run_canonical_audit()
