import itertools
import random
from dataclasses import replace
from pathlib import Path
import torch
import pytest
from graphbind.graph_canonical import canonical_graph_json
from graphbind.relational_adapters import AdapterBankLinear, active_adapter, bank_parameters, copy_adapter
from graphbind.relational_autoencoder import GraphFeatureReadout, relational_schema, contracts_equal
from graphbind.relational_features import NativeFeatureContract, NativeFeatureRecord
from graphbind.latent_graph_lm import VisualLatents
from graphbind.schema import Edge, Node, SceneGraph
from graphbind.relational_data import controlled_reset_suite,supervised_records
from graphbind.relational_evaluation import controlled_precision,family_interval
from graphbind.relational_training import CycleBudget,CycleBudgetExceeded,_pilot_gate,memory_guard
from graphbind.relational_optimization import valid_group_advantages
from graphbind.relational_evaluation import normalize_spatial_spelling
from graphbind.json_grammar import graph_parser_config


def relational_fixture(shared: bool = True) -> SceneGraph:
    return SceneGraph(nodes=[Node(id='personA',label='person',attributes=['red']),
        Node(id='personB',label='person',attributes=['blue']),Node(id='cup',label='cup'),Node(id='hat',label='hat')],
        edges=[Edge(source='personA',target='hat',predicate='wearing'),
            Edge(source='personA' if shared else 'personB',target='cup',predicate='holding'),
            Edge(source='personA',target='personB',predicate='left of'),
            Edge(source='personA',target='personB',predicate='next to')])


def test_canonical_graph_preserves_all_nodes_edges_and_ignores_ids_boxes_order():
    graph=relational_fixture();expected=canonical_graph_json(graph)
    for order in itertools.permutations(graph.nodes):
        ids={n.id:f'new_{i}' for i,n in enumerate(order)}
        altered=SceneGraph(nodes=[n.model_copy(update={'id':ids[n.id],'box':(.1,.1,.8,.8)}) for n in order],
            edges=[e.model_copy(update={'source':ids[e.source],'target':ids[e.target]}) for e in reversed(graph.edges)])
        assert canonical_graph_json(altered)==expected
    restored=SceneGraph.model_validate_json(expected)
    assert len(restored.nodes)==4 and len(restored.edges)==4
    assert sum(n.label=='person' for n in restored.nodes)==2


def test_canonical_form_preserves_direction_binding_and_global_topology():
    graph=relational_fixture()
    reversed_graph=graph.model_copy(update={'edges':[e.model_copy(update={'source':e.target,'target':e.source}) for e in graph.edges]})
    assert canonical_graph_json(graph)!=canonical_graph_json(reversed_graph)
    assert canonical_graph_json(graph)!=canonical_graph_json(relational_fixture(False))
    assert canonical_graph_json(graph,False)==canonical_graph_json(relational_fixture(False),False)
    nodes=[Node(id=str(i),label='object') for i in range(6)]
    cycle=SceneGraph(nodes=nodes,edges=[Edge(source=str(i),target=str((i+1)%6),predicate='next to') for i in range(6)])
    triangles=SceneGraph(nodes=nodes,edges=[Edge(source=str(i),target=str(3*(i//3)+(i+1)%3),predicate='next to') for i in range(6)])
    assert canonical_graph_json(cycle)!=canonical_graph_json(triangles)


def test_canonical_form_large_variable_inventory_has_no_slot_limit():
    graph=SceneGraph(nodes=[Node(id=str(i),label='unknow') for i in range(703)],
        edges=[Edge(source=str(i),target=str(i+1),predicate='part of') for i in range(0,702,2)])
    result=SceneGraph.model_validate_json(canonical_graph_json(graph))
    assert len(result.nodes)==703 and len(result.edges)==351


def native_fixture() -> tuple[NativeFeatureRecord, NativeFeatureContract]:
    contract=NativeFeatureContract(tokens=4,channels=8)
    values=torch.randn(4,4,8)
    latents=VisualLatents({'input_ids':torch.ones(1,3,dtype=torch.long)},values[0],list(values[1:]),contract.revision,'hash','prompt',2)
    return NativeFeatureRecord(values,latents,'hash',contract.fingerprint()),contract


def test_native_target_is_identical_to_every_parser_feature_level(tmp_path):
    record,contract=native_fixture();path=tmp_path/'native.pt';record.save(path)
    restored=NativeFeatureRecord.load(path,contract)
    torch.testing.assert_close(restored.values('spatial'),torch.stack([restored.latents.pooled,*restored.latents.deepstack]),atol=0,rtol=0)
    pooled=restored.parser_latents('pooled')
    for level,source in zip([pooled.pooled,*pooled.deepstack],restored.values('pooled')):
        torch.testing.assert_close(level,source.expand_as(level),atol=0,rtol=0)
    with pytest.raises(ValueError,match='contract'):NativeFeatureRecord.load(path,replace(contract,revision='wrong'))
    restored.latents.deepstack[0]=torch.zeros_like(restored.latents.deepstack[0]);restored.save(path)
    with pytest.raises(ValueError,match='identical'):NativeFeatureRecord.load(path,contract)


def test_bfloat16_pooled_target_exactly_matches_parser_reduction():
    record,contract=native_fixture()
    values=record.levels.bfloat16()
    record.levels=values;record.latents.pooled=values[0];record.latents.deepstack=list(values[1:])
    pooled=record.parser_latents('pooled')
    actual=torch.stack([pooled.pooled,*pooled.deepstack])[:,0:1]
    torch.testing.assert_close(actual,record.values('pooled'),atol=0,rtol=0)


def test_adapter_banks_are_independent_and_reference_snapshot_is_exact():
    torch.manual_seed(2)
    layer=AdapterBankLinear(torch.nn.Linear(8,8),('actor','decoder','reference'),2)
    module=torch.nn.Sequential(layer);x=torch.randn(3,8)
    with active_adapter(module,'actor'):
        module(x).square().mean().backward()
    assert layer.b['actor'].grad.norm()>0 and layer.b['decoder'].grad is None
    with torch.no_grad():layer.b['actor'].add_(.01)
    copy_adapter(module,'actor','reference')
    with active_adapter(module,'actor'):actor=module(x)
    with active_adapter(module,'reference'):reference=module(x)
    torch.testing.assert_close(actor,reference,atol=0,rtol=0)
    assert len(bank_parameters(module,'actor'))==2 and layer.active is None


def test_readout_shapes_and_schema_support_full_directed_multirelations():
    contract=NativeFeatureContract(tokens=4,channels=8)
    for arm,count in [('pooled',1),('spatial',4)]:
        readout=GraphFeatureReadout(8,contract,arm)
        assert readout(torch.randn(count,8)).shape==(4,count,8)
    schema=relational_schema({'objects':['<null>','<unknown>','person','cup'],
        'attributes':['red','blue'],'predicates':['holding','left of','next to']})
    assert schema['properties']['edges']['items']['properties']['predicate']['enum']==['holding','left of','next to']
    assert 'maxItems' not in schema['properties']['nodes']
    assert 'unknow' in schema['properties']['nodes']['items']['properties']['label']['enum']


def test_controlled_families_change_relations_and_binding_without_changing_bags(tmp_path):
    suite=controlled_reset_suite({'output_dir':str(tmp_path),'seed':9,'controlled_families':{'train':6,'dev':3,'test':3}})
    families=[];hashes=[]
    for split,rows in suite.items():
        families.append({r['source_group'] for r in rows});hashes.append({r['provenance']['image_sha256'] for r in rows})
        for a,b in zip(rows[::2],rows[1::2]):
            g,h=SceneGraph.model_validate(a['graph']),SceneGraph.model_validate(b['graph'])
            assert canonical_graph_json(g,False)==canonical_graph_json(h,False)
            assert canonical_graph_json(g)!=canonical_graph_json(h)
            assert a['provenance']['image_sha256']!=b['provenance']['image_sha256']
    for a,b in itertools.combinations(range(3),2):
        assert not families[a]&families[b] and not hashes[a]&hashes[b]


def test_precision_only_uses_explicit_complete_queries(tmp_path):
    suite=controlled_reset_suite({'output_dir':str(tmp_path),'seed':9,'controlled_families':{'train':3}})
    row=next(r for r in suite['train'] if r['kind']=='individual_binding');graph=SceneGraph.model_validate(row['graph'])
    mapping={'target_to_prediction':{n.id:n.id for n in graph.nodes}}
    extra=graph.model_copy(update={'edges':graph.edges+[Edge(source='h',target='a',predicate='above')]})
    result=controlled_precision(extra,graph,row,mapping)
    assert result['precision']==1. and result['recall']==1.
    natural={**row,'provenance':{'dataset':'gqa'}}
    with pytest.raises(ValueError,match='partial'):controlled_precision(extra,graph,natural,mapping)


def test_bootstrap_and_budget_keep_family_and_phase_boundaries(tmp_path,monkeypatch):
    result=family_interval([{'family':'a','n':1,'d':1},{'family':'a','n':1,'d':1},
                           {'family':'b','n':1,'d':1}],'n','d',9)
    assert result['families']==2 and result['ci95']==[1.,1.]
    assert family_interval([{'family':'empty','n':0,'d':0}],'n','d',9)['estimate'] is None
    clock=[0.];monkeypatch.setattr('graphbind.relational_training.time.monotonic',lambda:clock[0])
    budget=CycleBudget(tmp_path,{'diagnostics':10});budget.activate('diagnostics');clock[0]=7;budget.tick()
    assert budget.remaining('diagnostics')==3
    clock[0]=11
    with pytest.raises(CycleBudgetExceeded):budget.tick()
    budget.tick(enforce=False)


def test_joint_gate_rejects_graph_inflation_and_changed_valid_cohorts():
    before={'records':[{'id':'a','status':'valid_complete_graph'}],'failed':0,'valid':1,
        'fve_valid_graphs_only':.1,'positive_edge_coverage':.5,'mean_edges':2,'mean_nodes':3}
    after={**before,'fve_valid_graphs_only':.2}
    assert _pilot_gate(before,after)
    assert not _pilot_gate(before,{**after,'mean_edges':100})
    assert not _pilot_gate(before,{**after,'records':[{'id':'b','status':'valid_complete_graph'}]})


def test_empty_partial_annotations_are_not_empty_scene_supervision():
    rows=[{'id':'empty','source_group':'a','graph':{'nodes':[],'edges':[]}},
          {'id':'unknown','source_group':'b','graph':{'nodes':[{'id':'n','label':'unknow'}],'edges':[]}}]
    admitted,unlabeled=supervised_records(rows)
    assert [r['id'] for r in admitted]==['unknown']
    assert unlabeled[0]['id']=='empty' and unlabeled[0]['original_record_retained']
    assert len(rows)==2 and rows[1]['graph']['nodes'][0]['label']=='unknow'


def test_conditional_valid_graph_policy_has_exact_mse_and_kl_gradient():
    logits=torch.tensor([.3,-.5,.7],dtype=torch.float64,requires_grad=True)
    reference=torch.tensor([.2,-.4,.9],dtype=torch.float64).log_softmax(0)
    costs=torch.tensor([.2,.9],dtype=torch.float64);weight=.07
    conditional=logits[:2].softmax(0)
    reference_conditional=reference[:2].softmax(0)
    objective=(conditional*(costs+weight*(conditional.log()-reference_conditional.log()))).sum()
    expected=torch.autograd.grad(objective,logits,retain_graph=True)[0]
    surrogate=logits.new_zeros(())
    for a,b in itertools.product(range(2),repeat=2):
        indices=torch.tensor([a,b]);probability=(conditional[a]*conditional[b]).detach()
        current=logits.log_softmax(0)[indices]
        advantages=valid_group_advantages(costs[indices],current,reference[indices],weight)
        surrogate=surrogate+probability*(advantages*current).mean()
    actual=torch.autograd.grad(surrogate,logits)[0]
    torch.testing.assert_close(actual,expected,atol=1e-12,rtol=0)
    assert abs(float(actual[2]))<1e-12


def test_equal_float32_rewards_give_no_conditional_actor_gradient():
    costs=torch.full((3,),1.0451980829238892,dtype=torch.float32)
    current=torch.tensor([-1.2,-1.2,-1.2],requires_grad=True)
    advantages=valid_group_advantages(costs,current,current.detach(),.01)
    assert torch.equal(advantages,torch.zeros_like(costs))
    gradient=torch.autograd.grad((advantages*current).mean(),current)[0]
    assert torch.equal(gradient,torch.zeros_like(current))


def test_actor_conditional_decoder_reuses_blind_prediction_at_zero_contrast():
    from experiments.probe_cell_role_decoder import BASE_WIDTH, ROLE_WIDTH, prediction

    original = torch.ones((1,ROLE_WIDTH))
    delta = torch.zeros_like(original)
    delta[0,0] = 1.
    fields = torch.cat((torch.ones((1,BASE_WIDTH)),original,original),dim=1)
    basis = torch.ones((BASE_WIDTH,1))
    heads = {'blind':torch.ones((ROLE_WIDTH,1)), 'bound':torch.ones((ROLE_WIDTH,1))}
    blind = prediction(fields,heads,basis,'blind',conditional_roles=True)
    assert torch.equal(prediction(fields,heads,basis,'bound',conditional_roles=True),blind)
    for sign in (-1.,1.):
        fields[:,BASE_WIDTH+ROLE_WIDTH:] = original+sign*delta
        assert torch.equal(prediction(fields,heads,basis,'bound',conditional_roles=True),blind+sign)
        assert torch.equal(prediction(fields,heads,basis,'blind',conditional_roles=True),blind)


def test_spatial_spelling_view_does_not_merge_different_relations_or_change_raw_graph():
    graph=relational_fixture()
    altered=graph.model_copy(update={'edges':[e.model_copy(update={'predicate':'to the left of'}) if e.predicate=='left of' else e for e in graph.edges]})
    assert canonical_graph_json(normalize_spatial_spelling(altered))==canonical_graph_json(graph)
    assert any(e.predicate=='to the left of' for e in altered.edges)
    assert any(e.predicate=='holding' for e in normalize_spatial_spelling(altered).edges)


def test_actual_json_grammar_does_not_silently_cap_graphs_at_twenty_items():
    import json
    from lmformatenforcer import JsonSchemaParser
    schema=relational_schema({'objects':['unknow'],'attributes':['red'],'predicates':['next to']})
    parser=JsonSchemaParser(schema,config=graph_parser_config())
    value={'nodes':[{'id':f'n{i}','label':'unknow','attributes':[]} for i in range(32)],
        'edges':[{'source':f'n{i}','predicate':'next to','target':f'n{i+1}'} for i in range(31)]}
    for character in json.dumps(value,separators=(',',':')):
        assert character in parser.get_allowed_characters()
        parser=parser.add_character(character)
    assert parser.can_end()


def test_memory_guard_distinguishes_cold_swap_from_new_paging(tmp_path,monkeypatch):
    monkeypatch.setattr('graphbind.relational_training.ram_snapshot',lambda:{'available_ram_gib':100.,'swap_used_gib':1.2})
    paging=[0.];monkeypatch.setattr('graphbind.relational_training.swapout_gib',lambda:paging[0])
    settings={'output_dir':str(tmp_path),'minimum_available_ram_gib':20.,'maximum_new_swap_gib':.1}
    memory_guard(settings);memory_guard(settings)
    paging[0]=.2
    with pytest.raises(RuntimeError,match='new_swapout'):memory_guard(settings)


def test_native_contract_comparison_survives_json_tuple_list_roundtrip():
    import json
    original={'levels':('final','deepstack_5'),'channels':2560,'revision':'resolved'}
    restored=json.loads(json.dumps(original))
    assert contracts_equal(original,restored)
    assert not contracts_equal(original,{**restored,'channels':128})
