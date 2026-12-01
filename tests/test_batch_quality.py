from graphbind.annotation_client import AwaitingBatch
from graphbind.graph_completion import CompletedGraph,CompletedNode,CompletedEdge
from graphbind import batch_quality
import pytest


def test_full_canonical_review_defers_every_chunk_and_preserves_nodes(monkeypatch,tmp_path):
    nodes=[CompletedNode(id=name,label='object',attributes=[],region_ids=[],box=[0,0,1,1]) for name in ['a_one','a_two']]
    edges=[CompletedEdge(source='a_one',target='a_two',predicate=f'p{i}') for i in range(33)]
    graph=CompletedGraph(nodes=nodes,edges=edges,description='fixture')
    record={'annotation':graph.model_dump(),'graph':graph.symbols_only(),'regions':[]}
    monkeypatch.setattr(batch_quality,'audit_record',lambda record:{'conflicts':[]})
    calls=[]
    def pending(record,teacher,path,candidates):
        calls.append(len(candidates));raise AwaitingBatch('pending')
    monkeypatch.setattr(batch_quality,'audit_relations',pending)
    with pytest.raises(AwaitingBatch):batch_quality.audit_canonical_edges(record,None,tmp_path,lambda path,op:op())
    assert sorted(calls)==[1,16,16]
    def review(record,teacher,path,candidates):
        kept=[edge for edge in graph.edges if edge.predicate!='p0' or edge not in candidates]
        return {**record,'annotation':{**graph.model_dump(),'edges':[edge.model_dump() for edge in kept]},'localized_relation_audit':{}}
    monkeypatch.setattr(batch_quality,'audit_relations',review)
    result=batch_quality.audit_canonical_edges(record,None,tmp_path,lambda path,op:op())
    assert result['graph']['nodes']==record['graph']['nodes']
    assert len(result['graph']['edges'])==32
    assert result['canonical_edge_audit']['candidates']==33
    assert len(record['graph']['edges'])==33
