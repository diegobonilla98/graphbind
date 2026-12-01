from pathlib import Path
import hashlib
import json
import random
from .annotation_client import StructuredImageTeacher
from .discovery import DiscoveredRegion, RegionOrigin
from .graph_completion import CompletedEdge, CompletedGraph, validate_coverage
from .image_data import image_sha256
from .region_completion import crop_sheet
from .schema import StrictModel


class EdgeJudgment(StrictModel):
    index: int
    retain: bool
    reason: str


class RelationJudgments(StrictModel):
    judgments: list[EdgeJudgment]


def select_edges(graph: CompletedGraph, count: int, seed: int) -> list:
    if not 1 <= count <= 16:
        raise ValueError("Relation audit supports 1-16 pairs per crop sheet")
    rng=random.Random(seed)
    anchors=[e for e in graph.edges if e.source.startswith('a_') and e.target.startswith('a_')]
    remaining=[e for e in graph.edges if e not in anchors]
    rng.shuffle(anchors);rng.shuffle(remaining)
    selected=anchors[:count//2]+remaining[:count-len(anchors[:count//2])]
    if len(selected)<count:selected+=anchors[count//2:count//2+count-len(selected)]
    return selected


def audit_relations(record: dict, teacher: StructuredImageTeacher, sheet_path: Path, count: int=16,
                    candidates: list[CompletedEdge] | None=None) -> dict:
    if image_sha256(record['image_path'])!=record['image_sha256']:
        raise ValueError('Image content changed before localized relation audit')
    graph=CompletedGraph.model_validate(record['annotation']);nodes={n.id:n for n in graph.nodes}
    seed=int(hashlib.sha256(record['image_sha256'].encode()).hexdigest()[:16],16)
    edges=select_edges(graph,count,seed) if candidates is None else candidates
    if len(edges)>16:
        raise ValueError('A localized audit sheet supports at most 16 candidate pairs')
    if not edges:return record
    regions=[];candidates=[]
    for i,edge in enumerate(edges):
        source,target=nodes[edge.source],nodes[edge.target]
        for role,node in [('s',source),('t',target)]:
            regions.append(DiscoveredRegion(id=f'e{i:02d}_{role}',label=node.label,box=node.box,
                origins=[RegionOrigin(model='annotation_box',label=node.label,score=0,box=node.box)]))
        candidates.append({'index':i,'source':source.model_dump(),'target':target.model_dump(),
            'predicate':edge.predicate,'source_crop':f'e{i:02d}_s','target_crop':f'e{i:02d}_t'})
    crop_sheet(record['image_path'],regions,sheet_path)
    prompt=(
        "Check each directed relation using the ORIGINAL scene above and paired numbered source/target crops below. "
        "Do not trust prior model labels, boxes or relations: inspect them visually. Each pair eNN_s / eNN_t shows "
        "the source / target of candidate NN. Return each index exactly once. retain=true only when the positive "
        "relation is visually supported for THESE exact instances and direction. No inference from category stereotype "
        "or mere proximity. 'part of': constituent -> whole; 'in': contents -> container; 'on': entity -> support. "
        "Multiple physical people/animals with one category are distinct; check endpoint ownership. "
        "A crop overlapping an object does not automatically make that crop a physical part of it. "
        "If unsupported, unclear or directionally wrong, retain=false and explain. This only removes an unsupported "
        "positive assertion; it never creates a negative training label or deletes a node. "
        "All boxes are normalized xyxy of the original image.\nCandidates:\n"+json.dumps(candidates))
    result,metadata=teacher.generate(prompt,RelationJudgments,sheet_path)
    if sorted(j.index for j in result.judgments)!=list(range(len(edges))):
        raise ValueError('Localized relation audit must judge each index exactly once')
    rejected={j.index for j in result.judgments if not j.retain}
    remove={(edges[i].source,edges[i].target,edges[i].predicate) for i in rejected}
    graph.edges=[e for e in graph.edges if (e.source,e.target,e.predicate) not in remove]
    validate_coverage(graph,[DiscoveredRegion.model_validate(r) for r in record['regions']])
    return {**record,'annotation':graph.model_dump(),'graph':graph.symbols_only(),
        'localized_relation_audit':{'candidates':candidates,'judgments':result.model_dump()['judgments'],
            'request':metadata,'removed_positive_assertions':len(remove),'human_approved':False}}
