from experiments.train_natural_readiness_parser import role_evidence
from graphbind.schema import Edge, Node, SceneGraph


def test_role_evidence_requires_contextual_advantage_and_supported_edge():
    nodes = [Node(id='a', label='person'), Node(id='b', label='person'),
             Node(id='cup', label='cup'), Node(id='coat', label='coat')]
    holding = Edge(source='a',target='cup',predicate='holding')
    wearing = Edge(source='a',target='coat',predicate='wearing')
    reference = SceneGraph(nodes=nodes,edges=[holding,wearing])
    review = {'source':'a','target':'cup','predicate':'holding','wrong_source':'b'}
    positive = role_evidence(reference,reference,review)
    assert positive['outcome']=='original_supported' and positive['tested_edge_supported']
    foil = SceneGraph(nodes=nodes,edges=[holding.model_copy(update={'source':'b'}),wearing])
    assert role_evidence(foil,reference,review)['outcome']=='foil_preferred'
    context_only = SceneGraph(nodes=nodes,edges=[wearing])
    assert role_evidence(context_only,reference,review)['outcome']=='unresolved'
