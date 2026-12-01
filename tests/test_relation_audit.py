import hashlib
import pytest
from PIL import Image
from graphbind.graph_completion import CompletedGraph
from graphbind.relation_audit import EdgeJudgment, RelationJudgments, audit_relations, select_edges


def test_rejected_positive_edge_does_not_become_negative_or_delete_regions(tmp_path):
    image=tmp_path/'image.png';Image.new('RGB',(40,40),'red').save(image)
    graph={'nodes':[{'id':'a_food','label':'food','attributes':['red']},{'id':'a_bowl','label':'bowl','attributes':[]}],
        'edges':[{'source':'a_food','target':'a_bowl','predicate':'in'}]}
    annotation={'description':'Food and a bowl.','nodes':[{**n,'region_ids':[f'r{i}'],'box':[0.1,0.1,0.9,0.9]}
        for i,n in enumerate(graph['nodes'])],'edges':graph['edges']}
    regions=[{'id':f'r{i}','label':n['label'],'box':[0.1,0.1,0.9,0.9],
        'origins':[{'model':'detector','label':n['label'],'score':0.5,'box':[0.1,0.1,0.9,0.9]}]} for i,n in enumerate(graph['nodes'])]
    record={'image_path':str(image),'image_sha256':hashlib.sha256(image.read_bytes()).hexdigest(),
        'graph':graph,'annotation':annotation,'regions':regions}
    class Teacher:
        def generate(self,prompt,schema,path):
            assert path.exists() and schema is RelationJudgments
            return RelationJudgments(judgments=[EdgeJudgment(index=0,retain=False,reason='Containment not visible')]),{}
    result=audit_relations(record,Teacher(),tmp_path/'pairs.png',count=1)
    assert result['graph']['edges']==[] and len(result['graph']['nodes'])==2
    assert result['regions']==regions
    assert len(record['graph']['edges'])==1
    assert 'absent' not in str(result['graph'])


def test_edge_sample_is_repeatable_and_bounded():
    graph=CompletedGraph(nodes=[],edges=[],description='')
    assert select_edges(graph,16,17)==select_edges(graph,16,17)==[]
    with pytest.raises(ValueError,match='1-16'):
        select_edges(graph,17,17)
