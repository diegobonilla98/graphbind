import json
from pathlib import Path
import pytest
import requests
from graphbind.annotation_client import AwaitingBatch, TeacherModel
from graphbind.batch_teacher import BatchStore, BatchTeacher
from graphbind.schema import StrictModel


class Answer(StrictModel):
    value: str


class Response:
    def __init__(self,value=None,text=None):self.value=value;self.text=text or json.dumps(value)
    def json(self):return self.value
    def raise_for_status(self):pass


class Session:
    def __init__(self):self.lines=[];self.posts=0;self.metadata=None;self.uncertain=False
    def request(self,method,url,headers,timeout,**kwargs):
        if url.endswith('/files'):
            assert kwargs['data']['purpose']=='batch'
            self.lines=[json.loads(line) for line in kwargs['files']['file'][1].read().decode().splitlines()]
            return Response({'id':'file_input'})
        if url.endswith('/batches') and method=='POST':
            self.posts+=1;self.metadata=kwargs['json']['metadata']
            if self.uncertain:raise requests.Timeout('accepted, response lost')
            return Response({'id':'batch_1','status':'validating'})
        if url.endswith('/batches') and method=='GET':
            return Response({'data':[{'id':'batch_1','status':'in_progress','metadata':self.metadata}],'has_more':False})
        if url.endswith('/batches/batch_1'):return Response({'id':'batch_1','status':'completed','output_file_id':'file_output','error_file_id':None})
        if url.endswith('/files/file_output/content'):
            rows=[]
            for line in reversed(self.lines):
                raw={'status':'completed','model':'gpt-6-luna','id':'response',
                    'usage':{'input_tokens':100,'output_tokens':50},
                    'output':[{'type':'message','content':[{'type':'output_text','text':'{"value":"done"}'}]}]}
                rows.append(json.dumps({'custom_id':line['custom_id'],'response':{'status_code':200,'body':raw},'error':None}))
            return Response(text='\n'.join(rows))
        raise AssertionError((method,url))


def model():return TeacherModel(reasoning_effort='none',input_usd_per_million=.05,output_usd_per_million=.25)


def test_deferred_batch_submission_matching_and_costs(tmp_path,monkeypatch):
    monkeypatch.setenv('OPENAI_API_KEY','private-key')
    session=Session();store=BatchStore(tmp_path,model(),1.,session);teacher=BatchTeacher(model(),store)
    for prompt in ['first','second']:
        with pytest.raises(AwaitingBatch):teacher.generate(prompt,Answer)
    assert store.summary()['requests']=={'queued':2}
    assert len(store.submit())==1
    assert all(r['body']['reasoning']=={'effort':'none'} and r['url']=='/v1/responses' for r in session.lines)
    assert not store.submit()
    store.poll()
    for prompt in ['first','second']:
        answer,metadata=teacher.generate(prompt,Answer)
        assert answer.value=='done' and metadata['batch']
    assert store.summary()['requests']=={'completed':2}
    assert store.summary()['actual_estimated_usd']==pytest.approx(2*(100*.05+50*.25)/1e6)
    assert session.posts==1
    assert all('private-key' not in p.read_text() for p in tmp_path.rglob('*.json'))


def test_budget_blocks_upload_and_ambiguous_submission_recovers_without_duplicate(tmp_path,monkeypatch):
    monkeypatch.setenv('OPENAI_API_KEY','private-key')
    session=Session();store=BatchStore(tmp_path,model(),.000001,session);teacher=BatchTeacher(model(),store)
    with pytest.raises(AwaitingBatch):teacher.generate('first',Answer)
    assert store.submit()==[] and session.posts==0
    store.max_usd=1.;session.uncertain=True
    with pytest.raises(requests.Timeout):store.submit()
    session.uncertain=False
    assert store.submit()==[] and session.posts==1
    store.poll();assert teacher.generate('first',Answer)[0].value=='done'


def test_batch_never_accepts_reasoning_enabled_models(tmp_path):
    store=BatchStore(tmp_path,model(),1.,Session())
    with pytest.raises(ValueError,match='reasoning_effort=none'):
        BatchTeacher(TeacherModel(reasoning_effort='low'),store)
