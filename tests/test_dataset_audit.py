import pytest
from graphbind.dataset_audit import audit_record


def record():
    graph={'nodes':[{'id':'A','label':'person','attributes':[]},{'id':'B','label':'person','attributes':[]}],
        'edges':[{'source':'A','target':'B','predicate':'left of'},{'source':'B','target':'A','predicate':'left of'}]}
    return {'graph':graph,'annotation':{'description':'Two people.','nodes':[
        {**n,'region_ids':[f'r{i}'],'box':[0.1,0.1,0.9,0.9]} for i,n in enumerate(graph['nodes'])],
        'edges':graph['edges']},'regions':[{'id':f'r{i}','label':'unknow','box':[0.1,0.1,0.9,0.9],
            'origins':[{'model':'pf','label':'unknow','score':1.1,'box':[0.1,0.1,0.9,0.9]}]} for i in range(2)]}


def test_audit_flags_contradictory_directed_claims_without_inventing_negatives():
    source=record();audit=audit_record(source)
    assert audit['coverage_preserved'] and audit['conflicts'][0]['type']=='reversed_asymmetric_claims'
    assert len(source['graph']['edges'])==2
    assert all('status' not in e for e in source['graph']['edges'])
    source['annotation']['nodes'][0]['region_ids']=[]
    with pytest.raises(ValueError,match='missing'):
        audit_record(source)


def test_audit_detects_part_cycles_and_symbolic_metadata_leaks():
    source=record()
    for edges in [source['graph']['edges'],source['annotation']['edges']]:
        for edge in edges:edge['predicate']='part of'
    assert any(c['type']=='part_of_cycle' for c in audit_record(source)['conflicts'])
    source['graph']['nodes'][0]['confidence']=0.8
    with pytest.raises(ValueError,match='metadata'):
        audit_record(source)
