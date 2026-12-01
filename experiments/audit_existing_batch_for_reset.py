from pathlib import Path
import json
from graphbind.image_data import atomic_json,image_sha256

CONFIG=Path(__file__).resolve().parents[1]/'configs/relational_reset.json'
BATCH_RUN=Path('/home/boni/projects/graphbind/runs/bulk_luna_batch_20261103')


def audit(settings: dict) -> dict:
    snapshots={}
    for name in ['completion_check_20261104.json','canary_review_pending.json','status.json']:
        path=BATCH_RUN/name
        if path.exists():snapshots[name]={'sha256':image_sha256(path),'content':json.loads(path.read_text())}
    completion=snapshots.get('completion_check_20261104.json',{}).get('content',{})
    result={'source_snapshots':snapshots,'final_canary_graphs':completion.get('canary_final_graphs'),
        'canary_quarantined':completion.get('canary_quarantined'),'worker_state':completion.get('worker_state'),
        'admitted_to_reset_training':0,'paid_requests_made':0,'worker_or_ledger_modified':False,
        'scope':'Read-only local Batch readiness audit, not a live provider reconciliation. In-flight/uncertain jobs remain reserved; no resubmission, corpus admission or spending expansion.'}
    atomic_json(Path(settings['output_dir'])/'batch_readiness_audit.json',result)
    print(json.dumps({key:value for key,value in result.items() if key!='source_snapshots'},indent=2))
    return result


if __name__=='__main__':audit(json.loads(CONFIG.read_text()))
