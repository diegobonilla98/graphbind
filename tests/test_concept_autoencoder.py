import itertools
import torch
import pytest
from graphbind.concept_autoencoder import DiscreteConceptAutoencoder, SemanticConcept
from graphbind.schema import Edge, SceneGraph


def model_fixture():
    torch.manual_seed(17)
    concepts=[SemanticConcept(f'object_{i}', ('red',) if i%2 else ()) for i in range(12)]
    return DiscreteConceptAutoencoder(concepts,torch.randn(12,8),budget=3,rank=2,logit_scale=3.)


def test_concept_graph_roundtrip_is_a_strict_discrete_boundary():
    model=model_fixture();z=torch.nn.functional.normalize(torch.randn(4,8),dim=-1)
    selected=model.choose(model.scores(z),False);graph=model.graph(selected[0])
    fast=model.decode_symbols(selected[:1])[0]
    restored=model.reconstruct_graph(SceneGraph.model_validate_json(graph.model_dump_json()))
    permuted=graph.model_copy(update={'nodes':[n.model_copy(update={'id':f'new_{i}','box':(.1,.1,.9,.9)})
        for i,n in enumerate(reversed(graph.nodes))]})
    torch.testing.assert_close(fast,restored,atol=0,rtol=0)
    torch.testing.assert_close(restored,model.reconstruct_graph(permuted),atol=0,rtol=0)
    model.scores(z*0)
    torch.testing.assert_close(restored,model.reconstruct_graph(graph),atol=0,rtol=0)


def test_pl_selection_is_without_replacement_and_probabilities_normalize():
    model=DiscreteConceptAutoencoder([SemanticConcept(str(i)) for i in range(3)],torch.randn(3,4),budget=2)
    scores=torch.tensor([[.2,-.1,.7]])
    probability=sum(model.sequence_log_probs(scores,torch.tensor([pair])).exp() for pair in itertools.permutations(range(3),2))
    torch.testing.assert_close(probability,torch.ones(1),atol=1e-6,rtol=0)
    for _ in range(10):assert len(set(model.choose(scores,True)[0].tolist()))==2


def test_joint_reconstruction_updates_both_sides_without_graph_labels():
    model=model_fixture();z=torch.nn.functional.normalize(torch.randn(8,8),dim=-1)
    loss,_=model.joint_loss(z,torch.tensor(.1),samples=2,kl_weight=.03);loss.backward()
    assert model.encoder_b.weight.grad.norm()>0
    assert model.decoder.weight.grad.norm()>0
    with pytest.raises(ValueError,match='independent'):model.joint_loss(z,torch.tensor(.1),samples=1)


def test_concept_presence_mode_refuses_relations_instead_of_ignoring_them():
    model=model_fixture();graph=model.graph(torch.tensor([0,1,2]))
    graph=graph.model_copy(update={'edges':[Edge(source=graph.nodes[0].id,target=graph.nodes[1].id,predicate='left of')]})
    with pytest.raises(ValueError,match='no relational output'):model.reconstruct_graph(graph)
