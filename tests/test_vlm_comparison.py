import json
from pathlib import Path
import pytest
from PIL import Image
from graphbind.annotation_client import RequestLedger, TeacherModel
from graphbind.timed_luna import TimedLunaTeacher
from graphbind.vlm_comparison import ComparisonTask, VisualAnswers, diverse_regions, facts_task, normalized_category, scene_identity_checks, score_crop_labels, score_facts


def test_gold_answers_are_not_leaked_and_missing_answers_fail(tmp_path):
    image=tmp_path/'image.png';Image.new('RGB',(8,8)).save(image)
    facts=[{'id':'q','question':'What is visible?','options':['one','two'],'expected':'two','private_annotation':'never send this'}]
    task=facts_task({'image_path':str(image)},'test',facts)
    assert '"expected"' not in task.prompt and 'never send this' not in task.prompt
    assert score_facts({'answers':[{'id':'q','answer':'two'}]},facts)['correct']==1
    assert not score_facts({'answers':[{'id':'q','answer':'two'},{'id':'q','answer':'one'}]},facts)['valid_coverage']
    first=task.fingerprint();Image.new('RGB',(8,8),'white').save(image)
    assert task.fingerprint()!=first


def test_bounded_sampling_is_explicit_and_does_not_mutate_source():
    regions=[]
    for i in range(60):
        box=[i/100,0.,(i+.5)/100,.1]
        regions.append({'id':str(i),'label':'tree','box':box,'origins':[{'model':'test','label':'tree','score':.5,'box':box}]})
    source={'regions':regions}
    before=json.dumps(source)
    selected=diverse_regions(source)
    assert len(selected)==32 and len({r.id for r in selected})==32
    assert json.dumps(source)==before
    with pytest.raises(ValueError):diverse_regions(source,0)


def test_streaming_timing_uses_visible_output_and_completed_event(tmp_path):
    final={'id':'response','status':'completed','usage':{'input_tokens':10,'output_tokens':20,'output_tokens_details':{'reasoning_tokens':3}},'output':[]}

    class Response:
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def raise_for_status(self):pass
        def iter_lines(self):
            for event in [{'type':'response.created'},{'type':'response.output_text.delta','delta':'{}'},
                    {'type':'response.completed','response':final}]:
                yield b'data: '+json.dumps(event).encode()

    class Session:
        def post(self,*args,**kwargs):
            assert kwargs['stream'] and kwargs['json']['store'] is False
            return Response()

    teacher=TimedLunaTeacher(TeacherModel(),RequestLedger(tmp_path/'ledger',2,1),tmp_path/'cache')
    assert teacher._request(Session(),'fake-test-key','prompt',{},None)==final
    assert teacher.local.last_timing['visible_output_tokens']==17
    assert teacher.local.last_timing['ttft_seconds'] is not None


def test_crop_scoring_distinguishes_coverage_from_category_matches():
    gold=[{'region_id':'r1','accepted_labels':['broccoli cluster']}]
    assert normalized_category('Broccoli (cluster)')=='broccoli cluster'
    result=score_crop_labels({'regions':[{'id':'r1','label':'Broccoli (cluster)'}]},gold,['r1','r2'])
    assert result['correct']==1 and not result['valid_region_coverage']


def test_scene_identity_check_requires_correct_spatial_endpoints():
    graph={'nodes':[{'id':'A','label':'giraffe','region_ids':[],'box':[0.,0.,.4,1.]},
        {'id':'B','label':'giraffe','region_ids':[],'box':[.6,0.,1.,1.]}],
        'edges':[{'source':'A','target':'B','predicate':'left of'}]}
    score=scene_identity_checks(graph,'000000000025')
    assert score['exactly_two_giraffes'] and score['correct_left_right_relation']
    graph['edges'][0]['source'],graph['edges'][0]['target']='B','A'
    assert not scene_identity_checks(graph,'000000000025')['correct_left_right_relation']
