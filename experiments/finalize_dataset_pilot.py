from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import json
from graphbind.annotation_client import RequestLedger, StructuredImageTeacher, TeacherModel
from graphbind.dataset_audit import audit_record
from graphbind.duplicate_audit import audit_duplicates
from graphbind.image_data import atomic_json
from graphbind.relation_audit import audit_relations


ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/'configs/dataset_pilot.json'


def run_finalize(config_path: Path=CONFIG):
    settings=json.loads(config_path.read_text());output=ROOT/settings['output_dir']
    ledger=RequestLedger(ROOT/settings['ledger_path'],settings['max_calls'],settings['max_usd'],settings['requests_per_minute'])
    teacher=StructuredImageTeacher(TeacherModel(**settings['teacher']),ledger,ROOT/settings['cache_dir'],
        max_output_tokens=settings['max_output_tokens'],allow_paid_calls=settings['allow_paid_calls'],timeout=300)
    paths=sorted((output/'reviewed').glob('*.json'));rows=[];failures=[]
    def process(path):
        record=json.loads(path.read_text())
        result=audit_relations(record,teacher,output/'relation_crops'/f'{path.stem}.png')
        result=audit_duplicates(result,teacher,output/'duplicate_crops'/f'{path.stem}.png')
        audit=audit_record(result)
        atomic_json(output/'finalized'/path.name,result)
        return {'id':path.stem,**audit,'localized_audit':result.get('localized_relation_audit',{})}
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures={pool.submit(process,p):p for p in paths}
        for future in as_completed(futures):
            try:
                result=future.result();rows.append(result)
                print(json.dumps({'id':result['id'],'removed':result['localized_audit'].get('removed_positive_assertions',0),
                    'conflicts':len(result['conflicts'])}),flush=True)
            except Exception as error:
                failures.append({'id':futures[future].stem,'error':str(error)})
                print(json.dumps(failures[-1]),flush=True)
    atomic_json(output/'finalized_audit.json',{'images':rows,'failures':failures,'completed':len(rows),'budget':ledger.summary()})


if __name__=='__main__':
    run_finalize()
