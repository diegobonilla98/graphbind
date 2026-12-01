import torch
import pytest

from experiments.prepare_scoped_role_readout import LOCATION, at_fixed_site, padded_box, scoped_graph
from experiments.probe_scoped_role_readout import descriptors, direct_errors
from experiments.probe_scoped_role_residual import subtract_crossfit_baseline
from experiments.probe_natural_inventory_count import fixed_count_schema
from experiments.probe_closed_natural_references import finite_reference_schema
from experiments.probe_concordant_natural_roles import corroboration
from experiments.probe_autonomous_role_graphs import graph_seed
from experiments.probe_autonomous_native_roundtrip import graph_views,same_scope
from experiments.probe_item_role_cascade import ROLE_OPTIONS,joint_role_prompt
from experiments.probe_predicted_role_boxes import choose_distinct,decode_boxes
from experiments.probe_shared_tile_decoder import native_tiles
from experiments.probe_visual_item_exemplars import candidate_box,position_at
from experiments.probe_visual_role_grounding import grid_pool_weights
from experiments.train_relational_residual import reviewed_reassignment
from graphbind.graph_canonical import canonical_graph_json
from graphbind.schema import Edge, Node, SceneGraph


def test_scoped_role_preserves_inventory_and_locations_under_person_swap():
    source = SceneGraph(
        nodes=[Node(id='left',label='person',box=(.1,.1,.3,.9)),
               Node(id='right',label='person',box=(.7,.1,.9,.9)),
               Node(id='cup',label='cup',attributes=['red'],box=(.4,.4,.5,.5))],
        edges=[Edge(source='left',target='cup',predicate='holding'),
               Edge(source='left',target='right',predicate='left of')],
    )
    graph = scoped_graph(source,(384,384))
    foil = reviewed_reassignment(graph,{'source':'left','target':'cup','predicate':'holding','wrong_source':'right'})
    assert all(node.box is None for node in graph.nodes)
    assert {edge.predicate for edge in graph.edges} == {'holding',LOCATION}
    assert descriptors(graph,'inventory') == descriptors(foil,'inventory')
    assert descriptors(graph,'location') == descriptors(foil,'location')
    assert descriptors(graph,'unbound_interaction') == descriptors(foil,'unbound_interaction')
    assert descriptors(graph,'interaction') != descriptors(foil,'interaction')
    renamed = graph.model_dump()
    renamed['nodes'].reverse()
    for node in renamed['nodes']:
        node['id'] += '-renamed'
    for edge in renamed['edges']:
        edge['source'] += '-renamed'
        edge['target'] += '-renamed'
    renamed = SceneGraph.model_validate(renamed)
    assert canonical_graph_json(graph) == canonical_graph_json(renamed)
    assert descriptors(renamed,'interaction') == descriptors(graph,'interaction')


def test_site_is_fixed_after_letterbox_and_direct_error_accepts_counterfactual_queries():
    assert at_fixed_site(padded_box((.4,.4,.5,.55),(768,384)))
    assert not at_fixed_site(padded_box((.4,.0,.5,.2),(768,384)))
    target = torch.tensor([[0.,4.],[4.,0.],[1.5,2.5]])
    coefficients = torch.tensor([[.5,.5],[.75,.25]],dtype=torch.float64)
    difference = direct_errors(coefficients,target,torch.tensor([0,1]),torch.tensor([2,2]))
    assert difference.tolist() == [.25,.25]


def test_residual_anchor_coefficients_exclude_the_held_training_family():
    gram = torch.eye(6,dtype=torch.float64)
    folds = torch.tensor([0,1,2,0,1,2])
    coeff = subtract_crossfit_baseline(gram,torch.arange(6),folds,1.)
    assert torch.equal(coeff.diag(),torch.ones(6,dtype=torch.float64))
    assert coeff[0,3] == 0 and coeff[1,4] == 0 and coeff[2,5] == 0
    torch.testing.assert_close(coeff.sum(1),torch.zeros(6,dtype=torch.float64))


def test_count_probe_keeps_the_unrestricted_checkpoint_schema_unchanged(monkeypatch):
    monkeypatch.setattr('experiments.probe_natural_inventory_count.version',lambda _: '0.11.3')
    schema = {'properties':{'n':{'type':'array'},'e':{'type':'array'}}}
    bounded = fixed_count_schema(schema,4)
    assert bounded['properties']['n'] == {'type':'array','minItems':7,'maxItems':7}
    assert bounded['properties']['e'] == schema['properties']['e']
    assert schema['properties']['n'] == {'type':'array'}
    with pytest.raises(ValueError,match='positive integer'):
        fixed_count_schema(schema,0)


def test_finite_reference_guard_preserves_the_unrestricted_edge_schema(monkeypatch):
    monkeypatch.setattr('experiments.probe_natural_inventory_count.version',lambda _: '0.11.3')
    edge = {'minItems':3,'maxItems':3,'items':{'anyOf':[{'type':'integer'},{'enum':['holding']}]}}
    schema = {'properties':{'n':{'type':'array'},'e':{'items':edge}}}
    result = finite_reference_schema(schema,3)
    bounded = result['properties']['e']['items']
    assert bounded['items']['anyOf'][0] == {'type':'integer','enum':[0,1,2]}
    assert bounded['items']['anyOf'][1] == {'enum':['holding']}
    assert 'minItems' not in bounded and 'maxItems' not in bounded
    assert edge['items']['anyOf'][0] == {'type':'integer'} and edge['maxItems'] == 3


def test_corroboration_requires_the_same_physical_actor_and_item():
    psg = SceneGraph(nodes=[Node(id='left',label='person',box=(.1,.2,.4,.9)),
        Node(id='right',label='person',box=(.6,.2,.9,.9)),Node(id='cup',label='cup',box=(.35,.4,.45,.5))],
        edges=[Edge(source='left',target='cup',predicate='holding')])
    gqa = SceneGraph(nodes=[Node(id='one',label='man',box=(.1,.2,.4,.9)),
        Node(id='two',label='man',box=(.6,.2,.9,.9)),Node(id='thing',label='cup',box=(.35,.4,.45,.5))],
        edges=[Edge(source='one',target='thing',predicate='holding')])
    result = corroboration(psg,gqa)
    assert [match['psg'] for match in result] == [('left','holding','cup')]
    gqa.edges = [Edge(source='two',target='thing',predicate='holding')]
    assert corroboration(psg,gqa) == []


def test_grid_pool_preserves_cell_origin_and_normalizes_fractional_area():
    one_cell = grid_pool_weights((0,0,1/12,1/12))
    assert one_cell[0] == 1 and torch.count_nonzero(one_cell) == 1
    overlapping = grid_pool_weights((0,0,1/8,1/12))
    torch.testing.assert_close(overlapping[:2],torch.tensor([2/3,1/3]))
    assert torch.count_nonzero(overlapping) == 2


def test_image_only_proposals_cannot_use_one_detection_for_two_people():
    data = decode_boxes('{"objects":[{"label":"man","bbox_2d":[0,0,500,1000]},'
                        '{"label":"cup","bbox_2d":[250,300,400,500]}]}')
    case = {'subject_box':(0,0,.5,1),'foil_box':(.1,0,.6,1),'item_box':(.25,.30,.4,.5),
            'labels':['person','cup','person']}
    assert choose_distinct(data,case) is None
    data.append({'label':'person','box':(.1,0,.6,1)})
    assert choose_distinct(data,case) == ((0,1.),(2,1.),(1,1.))
    with pytest.raises(ValueError,match='coordinate space'):
        decode_boxes('{"objects":[{"label":"cup","bbox_2d":[0,0,1001,4]}]}')


def test_joint_role_choice_rotates_answers_without_exposing_the_expected_predicate():
    case = {'subject_box':(.05,.1,.38,.8),'foil_box':(.6,.0,.93,.8),'item_box':(.30,.4,.38,.5),
            'labels':['person','cup'],'predicate':'holding'}
    for rotation in range(len(ROLE_OPTIONS)):
        first,canonical = joint_role_prompt(case,rotation,True)
        swapped,other = joint_role_prompt(case,rotation,False)
        assert canonical == other
        assert first != swapped
        assert canonical[0] == ROLE_OPTIONS[rotation]
        assert joint_role_prompt(case | {'predicate':'wearing'},rotation,True) == (first,canonical)


def test_autonomous_graph_never_serializes_numeric_proposal_geometry():
    nodes,locations = graph_seed([{'label':'person','box':(.1,.1,.21,.7)},
                                  {'label':'cup','box':(.51,.42,.62,.53)}])
    graph = SceneGraph(nodes=nodes,edges=locations+[Edge(source='n0',target='n1',predicate='holding')])
    assert all(node.box is None for node in graph.nodes)
    assert {n.label for n in graph.nodes}=={'person','cup','middle left third of image','middle center third of image'}
    assert graph.symbols_only().model_dump()==graph.model_dump()


def test_native_tiles_preserve_each_activation_and_positive_box_grid_roundtrip():
    from graphbind.relational_features import NativeFeatureContract

    contract = NativeFeatureContract(channels=2)
    original = torch.arange(len(contract.levels)*contract.tokens*contract.channels).reshape(1,-1)
    tiled = native_tiles(original,contract)
    assert tiled.shape==(1,9,4*16*2)
    assert torch.equal(tiled.reshape(1,-1).sort().values,original)
    box = (.12,.29,.21,.43)
    idx,relative = position_at(box)
    assert candidate_box(idx,relative)==pytest.approx(box)


def test_scope_matched_roundtrip_uses_only_the_canonical_graph():
    graph = SceneGraph(nodes=[Node(id='p',label='man',attributes=['red']),Node(id='i',label='cup'),
        Node(id='w',label='wall')],edges=[Edge(source='p',target='i',predicate='holding')])
    matched = same_scope(graph)
    assert {node.label for node in matched.nodes}=={'person','cup'}
    assert {node.label for node in graph.nodes}=={'man','cup','wall'}
    assert all(not node.attributes and node.box is None for node in matched.nodes)
    for view in ('inventory','location','unbound','bound'):
        shuffled = SceneGraph(nodes=list(reversed(matched.nodes)),edges=matched.edges)
        torch.testing.assert_close(graph_views([matched],view),graph_views([shuffled],view))
