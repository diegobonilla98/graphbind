from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from .annotation_client import AwaitingBatch
from .graph_completion import CompletedGraph
from .dataset_audit import audit_record
from .relation_audit import audit_relations


def audit_canonical_edges(record: dict, teacher, directory: Path, saved_stage) -> dict:
    graph=CompletedGraph.model_validate(record['annotation'])
    conflicts=audit_record(record)['conflicts'];flagged=set()
    for conflict in conflicts:
        if 'edge' in conflict:flagged.add(tuple(conflict['edge']))
        flagged.update(tuple(edge) for edge in conflict.get('edges',[]))
    edges=[edge for edge in graph.edges if (edge.source.startswith('a_') and edge.target.startswith('a_')) or (edge.source,edge.target,edge.predicate) in flagged]
    chunks=[edges[index:index+16] for index in range(0,len(edges),16)]
    def check(index):
        return saved_stage(directory/f'{index:03d}.json',lambda:audit_relations(record,teacher,directory/f'{index:03d}.png',candidates=chunks[index]))
    results=[];waiting=False
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(check,index) for index in range(len(chunks))]
        for future in futures:
            try:results.append(future.result())
            except AwaitingBatch:waiting=True
    if waiting:raise AwaitingBatch('Canonical edge audits pending')
    remove=set()
    for result,chunk in zip(results,chunks):
        retained={(edge['source'],edge['target'],edge['predicate']) for edge in result['annotation']['edges']}
        remove.update((edge.source,edge.target,edge.predicate) for edge in chunk if (edge.source,edge.target,edge.predicate) not in retained)
    graph.edges=[edge for edge in graph.edges if (edge.source,edge.target,edge.predicate) not in remove]
    return {**record,'annotation':graph.model_dump(),'graph':graph.symbols_only(),
        'canonical_edge_audit':{'candidates':len(edges),'removed_positive_assertions':len(remove),
            'batches':[result['localized_relation_audit'] for result in results],'human_verified':False}}
