import json
import pytest
from graphbind.annotation_client import RequestLedger, StructuredImageTeacher, TeacherModel, token_cost
from graphbind.schema import StrictModel


class Answer(StrictModel):
    value: str


class Session:
    def __init__(self,complete=True):
        self.complete=complete
        self.payload=None

    def post(self,url,headers,json,timeout):
        self.payload=json
        raw={'status':'completed' if self.complete else 'incomplete','model':'test-model','id':'response',
            'usage':{'input_tokens':100,'input_tokens_details':{'cached_tokens':40},'output_tokens':50,
                'output_tokens_details':{'reasoning_tokens':20}},
            'output':[{'type':'message','content':[{'type':'output_text','text':'{"value":"ok"}'}]}]}
        class Response:
            def raise_for_status(self):pass
            def json(self):return raw
        return Response()


@pytest.mark.parametrize('complete',[True,False])
def test_billing_includes_incomplete_output_without_double_counting_reasoning(tmp_path,monkeypatch,complete):
    monkeypatch.setenv('OPENAI_API_KEY','private-test-key')
    ledger=RequestLedger(tmp_path/'budget.sqlite3',2,1.,100)
    session=Session(complete)
    model=TeacherModel(reasoning_effort=None,input_usd_per_million=1.,output_usd_per_million=2.,cached_input_usd_per_million=.1)
    teacher=StructuredImageTeacher(model,ledger,tmp_path/'cache',session=session,allow_paid_calls=True)
    if complete:
        result,meta=teacher.generate('Answer',Answer)
        assert result.value=='ok' and meta['usage']['reasoning_output_tokens']==20
    else:
        with pytest.raises(RuntimeError,match='incomplete'):
            teacher.generate('Answer',Answer)
    assert 'reasoning' not in session.payload
    assert ledger.summary()['charged_or_reserved_usd']==pytest.approx(.000164)
    assert teacher.last_cache_key
    for path in (tmp_path/'cache').glob('*.json'):
        assert 'private-test-key' not in path.read_text()


def test_default_cost_policy_preserves_standard_rate_estimates():
    assert token_cost(TeacherModel(input_usd_per_million=1.,output_usd_per_million=2.),
        {'input_tokens':100,'output_tokens':50,'cached_input_tokens':40,'reasoning_output_tokens':20})==pytest.approx(.0002)
    with pytest.raises(ValueError,match='Cached input'):
        token_cost(TeacherModel(),{'input_tokens':10,'output_tokens':10,'cached_input_tokens':11})
