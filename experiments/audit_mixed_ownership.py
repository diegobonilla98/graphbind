from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import json
from graphbind.annotation_client import RequestLedger, StructuredImageTeacher, TeacherModel
from graphbind.dataset_audit import audit_record
from graphbind.graph_completion import CompletedGraph
from graphbind.image_data import atomic_json
from graphbind.relation_audit import audit_relations


ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/'configs/dataset_pilot.json'


def run_ownership_audit(config_path: Path=CONFIG) -> dict:
    settings=json.loads(config_path.read_text());output=ROOT/settings['output_dir']
    ledger=RequestLedger(ROOT/settings['ledger_path'],settings['max_calls'],settings['max_usd'],settings['requests_per_minute'])
    teacher=StructuredImageTeacher(TeacherModel(**settings['teacher']),ledger,ROOT/settings['cache_dir'],
        max_output_tokens=settings['max_output_tokens'],allow_paid_calls=settings['allow_paid_calls'],timeout=300)
    records={};jobs=[];audits={}
    for path in sorted((output/'finalized').glob('*.json')):
        saved=output/'before_ownership_cleanup'/path.name
        if saved.exists():record=json.loads(saved.read_text())
        else:record=json.loads(path.read_text());atomic_json(saved,record)
        records[path.stem]=record;audits[path.stem]=[]
        graph=CompletedGraph.model_validate(record['annotation'])
        mixed={n.id for n in graph.nodes if any(t in n.label.lower() for t in ['mixed','scene','region',' and '])}
        edges=[e for e in graph.edges if e.source in mixed and e.predicate in {'part of','in','contains','same instance as'}]
        for start in range(0,len(edges),16):jobs.append((path.stem,start//16,edges[start:start+16]))
    def process(job):
        image_id,index,edges=job
        result=audit_relations(records[image_id],teacher,output/'ownership_crops'/image_id/f'{index:03d}.png',candidates=edges)
        audit=result['localized_relation_audit']
        atomic_json(output/'ownership_audit'/image_id/f'{index:03d}.json',audit)
        return image_id,audit
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures=[pool.submit(process,job) for job in jobs]
        for future in as_completed(futures):
            image_id,audit=future.result();audits[image_id].append(audit)
            print(json.dumps({'id':image_id,'checked':len(audit['judgments']),'removed':audit['removed_positive_assertions']}),flush=True)
    rows=[]
    for image_id,record in records.items():
        removed=set()
        for audit in audits[image_id]:
            candidates={c['index']:c for c in audit['candidates']}
            for judgment in audit['judgments']:
                if not judgment['retain']:
                    edge=candidates[judgment['index']];removed.add((edge['source']['id'],edge['target']['id'],edge['predicate']))
        graph=CompletedGraph.model_validate(record['annotation'])
        graph.edges=[e for e in graph.edges if (e.source,e.target,e.predicate) not in removed]
        result={**record,'annotation':graph.model_dump(),'graph':graph.symbols_only(),
            'mixed_region_ownership_audit':{'batches':audits[image_id],'removed_positive_assertions':len(removed)}}
        audit=audit_record(result);atomic_json(output/'finalized'/f'{image_id}.json',result)
        rows.append({'id':image_id,'checked':sum(len(a['judgments']) for a in audits[image_id]),'removed':len(removed),**audit})
    report={'images':rows,'jobs':len(jobs),'budget':ledger.summary()}
    atomic_json(output/'ownership_audit.json',report);return report


if __name__=='__main__':
    run_ownership_audit()
