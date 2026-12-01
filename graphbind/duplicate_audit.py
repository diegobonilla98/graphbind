from pathlib import Path
import json
from .annotation_client import StructuredImageTeacher
from .discovery import DiscoveredRegion, RegionOrigin
from .graph_completion import CompletedEdge, CompletedGraph, validate_coverage
from .region_completion import box_iou, crop_sheet
from .schema import StrictModel


class DuplicateDecision(StrictModel):
    index: int
    same_entity: bool
    reason: str


class DuplicateDecisions(StrictModel):
    decisions: list[DuplicateDecision]


def duplicate_candidates(record: dict, limit: int=16, minimum_iou: float=0.8,
                         canonical_only: bool=False) -> list[tuple[str,str]]:
    if not 0 < minimum_iou <= 1:
        raise ValueError('Duplicate IoU threshold must be in (0,1]')
    nodes=CompletedGraph.model_validate(record['annotation']).nodes
    owners={}
    for instance in record.get('visual_review',{}).get('corrections',{}).get('instances',[]):
        for member in instance['whole_node_ids']+instance['part_node_ids']:
            owners.setdefault(member,set()).add(instance['canonical_id'])
    pairs=[]
    for i,first in enumerate(nodes):
        if first.label=='unknow':continue
        for second in nodes[i+1:]:
            if canonical_only and not (first.id.startswith('a_') and second.id.startswith('a_')):continue
            if first.label!=second.label:continue
            if first.id in owners and second.id in owners and owners[first.id].isdisjoint(owners[second.id]):continue
            overlap=box_iou(first.box,second.box)
            if overlap>=minimum_iou:
                priority=int(first.id.startswith('a_'))+int(second.id.startswith('a_'))
                pairs.append((priority,overlap,first.id,second.id))
    return [(s,t) for _,_,s,t in sorted(pairs,reverse=True)[:limit]]


def merge_confirmed_duplicates(record: dict, pairs: list[tuple[str,str]], decisions: DuplicateDecisions,
                                minimum_iou: float=0.8) -> dict:
    if not 0 < minimum_iou <= 1:
        raise ValueError('Duplicate IoU threshold must be in (0,1]')
    if sorted(d.index for d in decisions.decisions)!=list(range(len(pairs))):
        raise ValueError('Duplicate audit must decide every candidate exactly once')
    graph=CompletedGraph.model_validate(record['annotation']);nodes={n.id:n for n in graph.nodes};parents={i:i for i in nodes}
    owners={i:set() for i in nodes}
    for instance in record.get('visual_review',{}).get('corrections',{}).get('instances',[]):
        for member in instance['whole_node_ids']+instance['part_node_ids']:
            owners[member].add(instance['canonical_id'])
    def find(node):
        while parents[node]!=node:
            node=parents[node]
        return node
    for decision in decisions.decisions:
        if not decision.same_entity:continue
        first,second=pairs[decision.index]
        if nodes[first].label=='unknow' or nodes[first].label!=nodes[second].label or box_iou(nodes[first].box,nodes[second].box)<minimum_iou:
            raise ValueError('Only identified same-category, high-overlap candidates may be merged after visual confirmation')
        roots={find(first),find(second)}
        owner_groups=[owners[root] for root in roots if owners[root]]
        if len(owner_groups)==2 and owner_groups[0].isdisjoint(owner_groups[1]):
            raise ValueError('Duplicate confirmation cannot merge protected distinct physical identities')
        representative=min(roots,key=lambda i:(not i.startswith('a_'),i))
        owners[representative]=set().union(*(owners[root] for root in roots))
        for root in roots:parents[root]=representative
    mapping={i:find(i) for i in nodes};kept={}
    for node in graph.nodes:
        representative=mapping[node.id]
        if representative not in kept:
            base=nodes[representative].model_copy(deep=True);base.region_ids=[];base.attributes=[];kept[representative]=base
        kept[representative].region_ids+=node.region_ids
        kept[representative].attributes=sorted(set(kept[representative].attributes+node.attributes))
    edges={(mapping[e.source],mapping[e.target],e.predicate) for e in graph.edges if mapping[e.source]!=mapping[e.target]}
    graph.nodes=list(kept.values());graph.edges=[CompletedEdge(source=s,target=t,predicate=p) for s,t,p in sorted(edges)]
    validate_coverage(graph,[DiscoveredRegion.model_validate(r) for r in record['regions']])
    result={**record,'annotation':graph.model_dump(),'graph':graph.symbols_only()}
    if 'visual_review' in result:
        result['visual_review']={**record['visual_review'],'corrections':{**record['visual_review']['corrections']}}
        instances={}
        for instance in record['visual_review']['corrections']['instances']:
            canonical=mapping[instance['canonical_id']]
            whole={mapping[i] for i in instance['whole_node_ids']}
            parts={mapping[i] for i in instance['part_node_ids']}-whole
            if canonical not in instances:instances[canonical]={**instance,'canonical_id':canonical,'whole_node_ids':[],'part_node_ids':[]}
            entry=instances[canonical];entry['whole_node_ids']=sorted(set(entry['whole_node_ids'])|whole)
            entry['part_node_ids']=sorted((set(entry['part_node_ids'])|parts)-set(entry['whole_node_ids']))
        result['visual_review']['corrections']['instances']=list(instances.values())
    result['duplicate_audit']={'candidates':pairs,'decisions':decisions.model_dump()['decisions'],
        'aliases':{i:r for i,r in mapping.items() if i!=r},'merged_nodes':len(nodes)-len(kept)}
    return result


def audit_duplicates(record: dict, teacher: StructuredImageTeacher, sheet_path: Path,
                     minimum_iou: float=0.8, canonical_only: bool=False) -> dict:
    pairs=duplicate_candidates(record,minimum_iou=minimum_iou,canonical_only=canonical_only)
    if not pairs:return merge_confirmed_duplicates(record,[],DuplicateDecisions(decisions=[]),minimum_iou)
    nodes={n['id']:n for n in record['annotation']['nodes']};regions=[];payload=[]
    for i,(first,second) in enumerate(pairs):
        for suffix,node_id in [('a',first),('b',second)]:
            node=nodes[node_id];regions.append(DiscoveredRegion(id=f'd{i:02d}_{suffix}',label=node['label'],box=node['box'],
                origins=[RegionOrigin(model='annotation_box',label=node['label'],score=0,box=node['box'])]))
        payload.append({'index':i,'first':nodes[first],'second':nodes[second]})
    crop_sheet(record['image_path'],regions,sheet_path)
    prompt=("Compare each numbered pair dNN_a/dNN_b in the crops below the original image. "
        "Are these two graph nodes duplicate views of EXACTLY THE SAME physical entity? High box overlap and equal "
        "category are only candidate hints, not proof. Two different people, eyes, legs, chairs or nested objects "
        "must stay distinct even when overlapping. A part and its whole are distinct. "
        "same_entity=true ONLY for clearly identical physical instances; otherwise false. "
        "All original regions will remain recorded even when duplicate graph nodes are merged. "
        "Return each index exactly once and explain. Coordinates are normalized xyxy.\n"+json.dumps(payload))
    decisions,metadata=teacher.generate(prompt,DuplicateDecisions,sheet_path)
    result=merge_confirmed_duplicates(record,pairs,decisions,minimum_iou);result['duplicate_audit']['request']=metadata
    return result
