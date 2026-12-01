import pytest
from graphbind.duplicate_audit import DuplicateDecision, DuplicateDecisions, duplicate_candidates, merge_confirmed_duplicates


def record():
    nodes=[{'id':'a_chair','label':'chair','attributes':['wooden'],'region_ids':['r0'],'box':[0.1,0.1,0.9,0.9]},
        {'id':'r_chair','label':'chair','attributes':['brown'],'region_ids':['r1'],'box':[0.11,0.1,0.9,0.9]},
        {'id':'r_unknown','label':'unknow','attributes':[],'region_ids':['r2'],'box':[0.11,0.1,0.9,0.9]}]
    edges=[{'source':'r_chair','target':'a_chair','predicate':'same instance as'},
        {'source':'r_unknown','target':'r_chair','predicate':'on'}]
    return {'annotation':{'nodes':nodes,'edges':edges,'description':'A chair.'},
        'graph':{'nodes':[{k:n[k] for k in ['id','label','attributes']} for n in nodes],'edges':edges},
        'regions':[{'id':f'r{i}','label':'unknow','box':[0.1,0.1,0.9,0.9],
            'origins':[{'model':'pf','label':'unknow','score':1.1,'box':[0.1,0.1,0.9,0.9]}]} for i in range(3)]}


def test_only_confirmed_duplicates_merge_and_all_regions_survive():
    source=record();pairs=duplicate_candidates(source)
    assert len(pairs)==1
    result=merge_confirmed_duplicates(source,pairs,DuplicateDecisions(decisions=[DuplicateDecision(index=0,same_entity=True,reason='same chair')]))
    assert len(result['graph']['nodes'])==2
    assert result['annotation']['nodes'][0]['region_ids']==['r0','r1']
    assert result['annotation']['nodes'][1]['label']=='unknow'
    assert result['graph']['edges']==[{'source':'r_unknown','target':'a_chair','predicate':'on'}]
    assert result['regions']==source['regions'] and len(source['graph']['nodes'])==3


def test_distinct_instance_inventory_blocks_merging_even_with_high_overlap():
    source=record();source['visual_review']={'corrections':{'instances':[
        {'canonical_id':'a_chair','whole_node_ids':['a_chair'],'part_node_ids':[],'distinguishing_attributes':[]},
        {'canonical_id':'r_chair','whole_node_ids':['r_chair'],'part_node_ids':[],'distinguishing_attributes':[]}]}}
    assert duplicate_candidates(source)==[]
    with pytest.raises(ValueError,match='distinct physical identities'):
        merge_confirmed_duplicates(source,[('a_chair','r_chair')],DuplicateDecisions(decisions=[DuplicateDecision(index=0,same_entity=True,reason='bad merge')]))


def test_partial_canonical_views_require_explicit_visual_confirmation():
    source=record();source['annotation']['nodes'][1]['id']='a_second_view'
    source['annotation']['nodes'][1]['box']=[.18,.18,.82,.82]
    for edge in source['annotation']['edges']:
        if edge['source']=='r_chair':edge['source']='a_second_view'
        if edge['target']=='r_chair':edge['target']='a_second_view'
    assert duplicate_candidates(source,canonical_only=True)==[]
    pairs=duplicate_candidates(source,minimum_iou=.6,canonical_only=True)
    assert len(pairs)==1
    declined=merge_confirmed_duplicates(source,pairs,DuplicateDecisions(decisions=[DuplicateDecision(index=0,same_entity=False,reason='distinct')]),minimum_iou=.6)
    assert len(declined['annotation']['nodes'])==3
    accepted=merge_confirmed_duplicates(source,pairs,DuplicateDecisions(decisions=[DuplicateDecision(index=0,same_entity=True,reason='same physical chair')]),minimum_iou=.6)
    assert len(accepted['annotation']['nodes'])==2
