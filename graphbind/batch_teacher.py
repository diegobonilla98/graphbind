from __future__ import annotations
from pathlib import Path
from contextlib import contextmanager
import hashlib
import json
import os
import sqlite3
import time
import requests
from .annotation_client import AwaitingBatch, StructuredImageTeacher, TeacherModel, exclusive_file, token_cost
from .image_data import atomic_json
from .schema import StrictModel


class BatchStore:
    def __init__(self, root: Path, model: TeacherModel, max_usd: float, session=None):
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True)
        self.path=self.root/'queue.sqlite3';self.model=model;self.max_usd=max_usd
        self.session=session or requests.Session()
        self.headers={'Authorization':'Bearer '+os.environ.get('OPENAI_API_KEY','')}
        model_path=self.root/'model.json'
        if model_path.exists() and json.loads(model_path.read_text())!=model.__dict__:
            raise ValueError('Batch model/rate settings changed; choose a new run directory')
        atomic_json(model_path,model.__dict__)
        with self.connect() as c:
            c.execute('PRAGMA journal_mode=WAL')
            c.execute('CREATE TABLE IF NOT EXISTS requests(key TEXT PRIMARY KEY, body_path TEXT, state TEXT, ceiling REAL, cost REAL, shard TEXT, error TEXT)')
            c.execute('CREATE TABLE IF NOT EXISTS shards(id TEXT PRIMARY KEY, state TEXT, input_path TEXT, file_id TEXT, batch_id TEXT, status TEXT)')
            c.execute('CREATE INDEX IF NOT EXISTS request_state ON requests(state)')

    @contextmanager
    def connect(self):
        connection=sqlite3.connect(self.path,timeout=60)
        connection.execute('PRAGMA busy_timeout=60000')
        try:
            with connection:yield connection
        finally:connection.close()

    def enqueue(self, key: str, body: dict, ceiling: float) -> None:
        path=self.root/'requests'/f'{key}.json'
        with exclusive_file(self.root/'requests'/f'{key}.lock'):
            if not path.exists():atomic_json(path,body)
        with self.connect() as c:
            c.execute('INSERT OR IGNORE INTO requests VALUES(?,?,?,?,?,?,?)',(key,str(path),'queued',ceiling,None,None,None))

    def summary(self) -> dict:
        with self.connect() as c:
            states=dict(c.execute('SELECT state,COUNT(*) FROM requests GROUP BY state'))
            used=c.execute("SELECT COALESCE(SUM(COALESCE(cost,ceiling)),0) FROM requests WHERE state!='queued'").fetchone()[0]
            actual=c.execute('SELECT COALESCE(SUM(cost),0) FROM requests').fetchone()[0]
            minimum=c.execute("SELECT MIN(ceiling) FROM requests WHERE state='queued'").fetchone()[0]
            batches=[dict(zip(['id','state','batch_id'],r)) for r in c.execute('SELECT id,state,batch_id FROM shards')]
        return {'requests':states,'charged_or_reserved_usd':used,'actual_estimated_usd':actual,'max_usd':self.max_usd,
            'minimum_queued_reservation':minimum,'batches':batches}

    def _api(self,method: str,path: str,**kwargs):
        if not os.environ.get('OPENAI_API_KEY'):raise RuntimeError('Missing OPENAI_API_KEY; activate the DGX environment')
        response=self.session.request(method,'https://api.openai.com/v1'+path,headers=self.headers,timeout=180,**kwargs)
        response.raise_for_status();return response

    def submit(self, max_active: int=2, max_rows: int=128, max_bytes: int=64_000_000) -> list[str]:
        if not 1<=max_rows<=50000 or not 1<=max_bytes<=190_000_000 or max_active<1:
            raise ValueError('Batch limits require 1-50000 rows, at most 190 MB and a positive active-job limit')
        if self.max_usd<=0:raise RuntimeError('A positive approved spending cap is required before Batch submission')
        with self.connect() as c:
            uncertain=c.execute("SELECT id FROM shards WHERE state='submitting'").fetchall()
        for (shard_id,) in uncertain:self.recover_submission(shard_id)
        submitted=[]
        while True:
            with self.connect() as c:
                c.execute('BEGIN IMMEDIATE')
                active=c.execute("SELECT COUNT(*) FROM shards WHERE state IN ('reserved','submitting','active')").fetchone()[0]
                if active>=max_active:return submitted
                used=c.execute("SELECT COALESCE(SUM(COALESCE(cost,ceiling)),0) FROM requests WHERE state!='queued'").fetchone()[0]
                rows=c.execute("SELECT key,body_path,ceiling FROM requests WHERE state='queued' ORDER BY rowid LIMIT ?",(max_rows,)).fetchall()
                selected=[];lines=[];size=0;reserve=0.
                for key,body_path,ceiling in rows:
                    body=json.loads(Path(body_path).read_text())
                    line=json.dumps({'custom_id':key,'method':'POST','url':'/v1/responses','body':body},separators=(',',':'))+'\n'
                    length=len(line.encode())
                    if length>max_bytes:raise ValueError('One request exceeds the configured Batch file limit')
                    if selected and size+length>max_bytes:break
                    if used+reserve+ceiling>self.max_usd:break
                    selected.append(key);lines.append(line);size+=length;reserve+=ceiling
                if not selected:return submitted
                shard_id=hashlib.sha256('|'.join(selected).encode()).hexdigest()
                path=self.root/'shards'/f'{shard_id}.jsonl';path.parent.mkdir(exist_ok=True)
                path.write_text(''.join(lines))
                c.execute('INSERT INTO shards VALUES(?,?,?,?,?,?)',(shard_id,'reserved',str(path),None,None,None))
                c.executemany("UPDATE requests SET state='reserved',shard=? WHERE key=?",[(shard_id,k) for k in selected])
            self._submit_shard(shard_id);submitted.append(shard_id)

    def _submit_shard(self, shard_id: str) -> None:
        with self.connect() as c:row=c.execute('SELECT input_path,file_id FROM shards WHERE id=?',(shard_id,)).fetchone()
        path,file_id=row
        if not file_id:
            with Path(path).open('rb') as handle:
                file_id=self._api('POST','/files',data={'purpose':'batch'},files={'file':(Path(path).name,handle,'application/jsonl')}).json()['id']
            with self.connect() as c:c.execute('UPDATE shards SET file_id=? WHERE id=?',(file_id,shard_id))
        with self.connect() as c:c.execute("UPDATE shards SET state='submitting' WHERE id=?",(shard_id,))
        payload={'input_file_id':file_id,'endpoint':'/v1/responses','completion_window':'24h',
            'metadata':{'project':'graphbind','shard':shard_id,'run':self.root.parent.name}}
        try:result=self._api('POST','/batches',json=payload).json()
        except requests.HTTPError as error:
            if error.response.status_code in {400,401,403,404,422}:
                with self.connect() as c:
                    c.execute("UPDATE shards SET state='terminal',status='submission_rejected' WHERE id=?",(shard_id,))
                    c.execute("UPDATE requests SET state='error',cost=0,error=? WHERE shard=?",(error.response.text[:4000],shard_id))
            raise
        atomic_json(self.root/'shards'/f'{shard_id}.receipt.json',result)
        with self.connect() as c:
            c.execute("UPDATE shards SET state='active',batch_id=?,status=? WHERE id=?",(result['id'],result['status'],shard_id))
            c.execute("UPDATE requests SET state='submitted' WHERE shard=?",(shard_id,))

    def recover_submission(self, shard_id: str) -> None:
        receipt=self.root/'shards'/f'{shard_id}.receipt.json'
        found=json.loads(receipt.read_text()) if receipt.exists() else None
        after=None
        while found is None:
            params={'limit':100}
            if after:params['after']=after
            listing=self._api('GET','/batches',params=params).json()
            matches=[b for b in listing['data'] if (b.get('metadata') or {}).get('shard')==shard_id]
            if matches:found=matches[0];break
            if not listing.get('has_more'):break
            after=listing['last_id']
        if found is None:
            raise RuntimeError(f'Batch submission outcome unknown for {shard_id}; held reservation and stopped to prevent duplicate paid submission')
        with self.connect() as c:
            c.execute("UPDATE shards SET state='active',batch_id=?,status=? WHERE id=?",(found['id'],found['status'],shard_id))
            c.execute("UPDATE requests SET state='submitted' WHERE shard=?",(shard_id,))

    def poll(self) -> None:
        with self.connect() as c:rows=c.execute("SELECT id,state,batch_id FROM shards WHERE state IN ('reserved','submitting','active')").fetchall()
        for shard_id,state,batch_id in rows:
            if state=='reserved':self._submit_shard(shard_id);continue
            if state=='submitting':self.recover_submission(shard_id);continue
            result=self._api('GET',f'/batches/{batch_id}').json()
            atomic_json(self.root/'shards'/f'{shard_id}.status.json',result)
            if result['status'] not in {'completed','failed','expired','cancelled'}:
                with self.connect() as c:c.execute('UPDATE shards SET status=? WHERE id=?',(result['status'],shard_id))
                continue
            seen=set()
            for field in ['output_file_id','error_file_id']:
                if not result.get(field):continue
                content=self._api('GET',f"/files/{result[field]}/content").text
                path=self.root/'shards'/f'{shard_id}.{field}.jsonl';path.write_text(content)
                for line in content.splitlines():
                    if not line.strip():continue
                    item=json.loads(line);key=item['custom_id'];body=(item.get('response') or {}).get('body')
                    with self.connect() as c:request=c.execute('SELECT shard FROM requests WHERE key=?',(key,)).fetchone()
                    if request is None or request[0]!=shard_id or key in seen:
                        raise ValueError('Batch output contains an unknown, mismatched or duplicate custom_id')
                    seen.add(key)
                    if body is not None and body.get('usage'):
                        atomic_json(self.root/'responses'/f'{key}.json',body)
                        usage=body['usage'];metrics={'input_tokens':usage['input_tokens'],'output_tokens':usage['output_tokens'],
                            'cached_input_tokens':usage.get('input_tokens_details',{}).get('cached_tokens',0)}
                        cost=token_cost(self.model,metrics)
                        with self.connect() as c:
                            ceiling=c.execute('SELECT ceiling FROM requests WHERE key=?',(key,)).fetchone()[0]
                            c.execute("UPDATE requests SET state='received',cost=? WHERE key=?",(cost,key))
                        if cost>ceiling:raise RuntimeError('Actual token usage exceeded reserved Batch cost; further submissions stopped')
                    else:
                        error=item.get('error') or body or item.get('response')
                        with self.connect() as c:c.execute("UPDATE requests SET state='error',cost=0,error=? WHERE key=?",(json.dumps(error),key))
            with self.connect() as c:
                c.execute("UPDATE requests SET state='error',error=? WHERE shard=? AND state='submitted'",(json.dumps(result.get('errors') or {'status':result['status']}),shard_id))
                c.execute("UPDATE shards SET state='terminal',status=? WHERE id=?",(result['status'],shard_id))


class BatchTeacher(StructuredImageTeacher):
    def __init__(self, model: TeacherModel, store: BatchStore, max_output_tokens: int=8192):
        if model.provider!='openai' or model.reasoning_effort!='none':
            raise ValueError('Batch labeling requires OpenAI with explicit reasoning_effort=none')
        super().__init__(model,None,store.root/'parsed',max_output_tokens=max_output_tokens,allow_paid_calls=False)
        self.store=store

    def generate(self, prompt: str, schema: type[StrictModel], image_path: str | Path | None=None,json_schema: dict | None=None):
        structure,encoded,key=self.prepare_request(prompt,schema,image_path,json_schema)
        with exclusive_file(self.cache/f'{key}.lock'):
            return self._generate_prepared(prompt,schema,structure,encoded,key)

    def _generate_prepared(self,prompt,schema,structure,encoded,key):
        path=self.cache/f'{key}.json'
        if path.exists():
            saved=json.loads(path.read_text());return schema.model_validate(saved['parsed']),{**saved['metadata'],'cache_hit':True}
        raw_path=self.store.root/'responses'/f'{key}.json'
        if raw_path.exists():
            raw=json.loads(raw_path.read_text())
            try:
                usage,metadata,text=self._parse(raw);parsed=schema.model_validate_json(text)
            except (ValueError,RuntimeError,KeyError) as error:
                with self.store.connect() as c:c.execute("UPDATE requests SET state='invalid',error=? WHERE key=?",(str(error),key))
                raise
            metadata.update(provider='openai',model=self.model.model,usage=usage,estimated_usd=token_cost(self.model,usage),cache_key=key,batch=True)
            atomic_json(path,{'parsed':parsed.model_dump(),'metadata':metadata})
            with self.store.connect() as c:c.execute("UPDATE requests SET state='completed' WHERE key=?",(key,))
            return parsed,metadata
        with self.store.connect() as c:row=c.execute('SELECT state,error FROM requests WHERE key=?',(key,)).fetchone()
        if row and row[0]=='error':raise RuntimeError(f'Batch request failed {key}: {row[1]}')
        content=[{'type':'input_text','text':prompt}]
        if encoded:content.append({'type':'input_image','image_url':'data:image/jpeg;base64,'+encoded,'detail':'high'})
        body={'model':self.model.model,'input':[{'role':'user','content':content}],
            'reasoning':{'effort':'none'},'text':{'format':{'type':'json_schema','name':'annotation','strict':True,'schema':structure}},
            'max_output_tokens':self.max_output_tokens,'store':False}
        ceiling=((len(prompt.encode())+len(json.dumps(structure).encode())+2048+(20000 if encoded else 0))*self.model.input_usd_per_million+
            self.max_output_tokens*self.model.output_usd_per_million)/1e6
        self.store.enqueue(key,body,ceiling)
        raise AwaitingBatch(key)
