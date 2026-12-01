import pytest
from graphbind.annotation_client import TeacherModel
from graphbind.batch_teacher import BatchStore
from graphbind.batch_teacher import BatchTeacher
from graphbind.batch_recovery import RecoveryBatchTeacher
from graphbind.schema import StrictModel


class Answer(StrictModel):
    value: str


def test_final_message_recovery_retains_usage_and_rejects_malformed_final(tmp_path):
    model=TeacherModel(reasoning_effort='none')
    teacher=RecoveryBatchTeacher(model,BatchStore(tmp_path,model,50))
    raw={'status':'completed','model':'gpt-6-luna','id':'test','usage':{'input_tokens':120,'output_tokens':40},
        'output':[{'type':'message','content':[{'type':'output_text','text':'malformed draft'}]},
                  {'type':'message','content':[{'type':'output_text','text':'{"value":"final"}'}]}]}
    usage,metadata,text=teacher._parse(raw)
    assert Answer.model_validate_json(text).value=='final'
    assert usage['output_tokens']==40 and metadata['assistant_message_count']==2
    assert len(raw['output'])==2
    raw['output'][-1]['content'][0]['text']='broken final'
    with pytest.raises(ValueError):Answer.model_validate_json(teacher._parse(raw)[2])


def test_incomplete_response_queues_distinct_repair_but_other_runtime_errors_propagate(tmp_path,monkeypatch):
    model=TeacherModel(reasoning_effort='none');teacher=RecoveryBatchTeacher(model,BatchStore(tmp_path,model,50))
    prompts=[]
    def generate(self,prompt,*args):
        prompts.append(prompt)
        if len(prompts)==1:raise RuntimeError('OpenAI output was incomplete or blocked')
        return Answer(value='fixed'),{}
    monkeypatch.setattr(BatchTeacher,'generate',generate)
    assert teacher.generate('original',Answer)[0].value=='fixed'
    assert len(prompts)==2 and prompts[0]!=prompts[1]
    def budget_error(*args):raise RuntimeError('Budget exceeded')
    monkeypatch.setattr(BatchTeacher,'generate',budget_error)
    with pytest.raises(RuntimeError,match='Budget exceeded'):teacher.generate('original',Answer)
