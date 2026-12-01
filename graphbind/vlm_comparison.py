from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import re
from pydantic import Field
from .annotation_client import strict_json_schema
from .discovery import DiscoveredRegion
from .graph_completion import CompletedGraph
from .region_completion import RegionCompletion, crop_sheet
from .schema import StrictModel


class VisualAnswer(StrictModel):
    id: str
    answer: str


class VisualAnswers(StrictModel):
    answers: list[VisualAnswer]


@dataclass
class ComparisonTask:
    id: str
    kind: str
    image_id: str
    image_path: str
    prompt: str
    schema: type[StrictModel]
    max_tokens: int

    def fingerprint(self):
        return hashlib.sha256(json.dumps({"prompt": self.prompt, "image": hashlib.sha256(Path(self.image_path).read_bytes()).hexdigest(),
            "schema": self.schema.model_json_schema(), "max_tokens": self.max_tokens}, sort_keys=True).encode()).hexdigest()


def diverse_regions(record: dict, count=32) -> list[DiscoveredRegion]:
    if count < 1:
        raise ValueError("Comparison sample size must be positive")
    regions = [DiscoveredRegion.model_validate(r) for r in record["regions"]]
    named = [r for r in regions if r.label != "unknow"][:count//2]
    unknown = [r for r in regions if r.label == "unknow"]
    selected, occupied = list(named), set()
    for r in unknown:
        x1,y1,x2,y2 = r.box
        area = (x2-x1)*(y2-y1)
        key = (min(3,int((x1+x2)*2)), min(3,int((y1+y2)*2)), 0 if area<.01 else 1 if area<.1 else 2)
        if key not in occupied:
            selected.append(r)
            occupied.add(key)
            if len(selected) == count:
                return selected
    for r in regions:
        if r.id not in {x.id for x in selected}:
            selected.append(r)
            if len(selected) == count:
                break
    return selected


def with_schema(prompt: str, schema: type[StrictModel]):
    return prompt + "\nReturn ONLY JSON matching this schema, without markdown or reasoning:\n" + json.dumps(strict_json_schema(schema.model_json_schema()), separators=(",", ":"))


def scene_task(record: dict, image_id: str) -> ComparisonTask:
    named = [r for r in record["regions"] if r["label"] != "unknow"]
    sampled = diverse_regions(record)
    proposals = {r["id"]: r for r in named}
    proposals.update({r.id:r.model_dump() for r in sampled})
    prompt = (
        "Build a scene-level directed graph of distinct visible physical objects and recognizable parts from the ORIGINAL IMAGE. "
        "These are fallible YOLOE/PF-RPN region hypotheses: correct labels using the image. No fixed ontology. "
        "This is a bounded comparison using ALL named detector proposals plus a fixed diverse region sample, not exhaustive annotation. "
        "Use simple category labels and short atomic attributes for visible colors, shape, material and pattern. "
        "Enumerate separate instances. Two giraffes or containers sharing a category must remain distinct IDs. "
        "Keep each individual's head, neck, eyes, legs and other parts attached to that individual. "
        "Do not create multiple physical individuals from overlapping duplicate boxes. Include important missed visible entities. "
        "No inferred age, hidden posture, or eating from head position alone. No negative/uncertainty statuses. "
        "Unknown identity remains 'unknow'. IDs start a_; region_ids=[] for all nodes (this stage creates scene anchors). "
        "Boxes are tight normalized xyxy in the original image. Source is subject, target is object. "
        "'part of': part -> whole; 'in': contents -> container; 'on': supported entity -> support. "
        "Include visible left/right relationships between repeated instances. Edges must reference exact existing IDs, no self edges. "
        "Several predicates per ordered pair allowed. PF native scores can exceed one and are not probabilities. "
        "Keep output concise while covering the main entities and recognizable parts.\n"
        + json.dumps({"image_size":record["image_size"],"total_discovered_regions":len(record["regions"]),
            "comparison_proposals":list(proposals.values())},separators=(",", ":")))
    return ComparisonTask(image_id+"_scene","scene",image_id,record["image_path"],with_schema(prompt,CompletedGraph),CompletedGraph,4096)


def facts_task(record: dict, image_id: str, facts: list[dict]) -> ComparisonTask:
    questions = [{k:v for k,v in f.items() if k in {"id","question","options"}} for f in facts]
    prompt = "Inspect the original image. Answer every question ID exactly once, using EXACTLY one of its offered answers. These are independent visual checks; do not infer invisible activity or age.\n" + json.dumps(questions)
    return ComparisonTask(image_id+"_facts","facts",image_id,record["image_path"],with_schema(prompt,VisualAnswers),VisualAnswers,1024)


def crop_task(record: dict, image_id: str, anchors: CompletedGraph, directory: Path) -> ComparisonTask:
    selected = diverse_regions(record)
    sheet = directory / "sheets" / f"{image_id}.png"
    crop_sheet(record["image_path"],selected,sheet)
    prompt = (
        "The attached sheet shows the ORIGINAL image at top and numbered crops below. Label EVERY listed region ID exactly once. "
        "Correct fallible detector names using the crop and original context. Distinguish whole objects from parts and background. "
        "Preserve separate physical individuals, even if category labels match. Never assign a left animal's head/neck to a right animal. "
        "Use simple supported categories and atomic visual attributes; no inferred age or hidden activity. "
        "Unidentified regions must remain with literal label 'unknow'; never omit a region. "
        "alias_id defaults to null. Use a canonical anchor ID only for the SAME entity with EXACT category match and IoU>=0.6. "
        "A part cannot alias its whole. If unsure about aliasing, retain a separate node with alias_id=null. "
        "Edges are positive directed facts FROM current region IDs TO current region IDs or canonical anchor IDs. "
        "'part of': part -> whole; 'in': contents -> container. No self relations. Do not use labels as IDs. "
        "Normalized xyxy coordinates refer to the original image; PF scores may exceed 1 and are not probabilities. "
        "Canonical context is fixed for ALL compared models to isolate crop correction (this subtest uses Luna anchors).\n"
        + "Canonical anchors:\n" + anchors.model_dump_json() + "\nCurrent regions and provenance:\n"
        + json.dumps([r.model_dump() for r in selected],separators=(",", ":")))
    return ComparisonTask(image_id+"_crops","crops",image_id,str(sheet),with_schema(prompt,RegionCompletion),RegionCompletion,4096)


def score_facts(output: dict, facts: list[dict]) -> dict:
    answers = output.get("answers",[])
    ids = [a.get("id") for a in answers]
    if len(ids)!=len(set(ids)) or set(ids)!={f['id'] for f in facts}:
        return {"correct":0,"total":len(facts),"valid_coverage":False,"errors":["Missing, extra or duplicate answer IDs"]}
    mapping={a['id']:a['answer'].strip().lower() for a in answers}
    errors=[{"id":f['id'],"expected":f['expected'],"actual":mapping[f['id']]} for f in facts if mapping[f['id']]!=f['expected'].lower()]
    return {"correct":len(facts)-len(errors),"total":len(facts),"valid_coverage":True,"errors":errors}


def normalized_category(label: str):
    return " ".join(re.sub(r"[^a-z0-9 ]", " ",label.lower()).split())


def score_crop_labels(output: dict, gold: list[dict], selected_ids: list[str]) -> dict:
    rows=output.get('regions',[])
    ids=[r.get('id') for r in rows]
    coverage=len(ids)==len(set(ids)) and set(ids)==set(selected_ids)
    mapping={r.get('id'):normalized_category(r.get('label','')) for r in rows}
    errors=[]
    for item in gold:
        label=mapping.get(item['region_id'])
        if label not in {normalized_category(x) for x in item['accepted_labels']}:
            errors.append({'region_id':item['region_id'],'accepted':item['accepted_labels'],'actual':label})
    return {'correct':len(gold)-len(errors),'total':len(gold),'valid_region_coverage':coverage,'errors':errors}


def scene_identity_checks(graph: dict,image_id: str) -> dict:
    nodes=graph.get('nodes',[]);edges=graph.get('edges',[])
    result={'nodes':len(nodes),'edges':len(edges),
        'anchor_protocol':all(n['id'].startswith('a_') and n['region_ids']==[] for n in nodes)}
    if image_id=='000000000025':
        giraffes=[n for n in nodes if normalized_category(n['label'])=='giraffe']
        result['exactly_two_giraffes']=len(giraffes)==2
        if len(giraffes)==2:
            left,right=sorted(giraffes,key=lambda n:n['box'][0]+n['box'][2])
            accepted={(left['id'],right['id'],'left of'),(right['id'],left['id'],'right of')}
            result['correct_left_right_relation']=any((e['source'],e['target'],e['predicate'].lower().replace('_',' ')) in accepted for e in edges)
            node_map={n['id']:n for n in nodes}
            result['animal_not_part_of_tree']=not any(e['source'] in {left['id'],right['id']} and
                'tree' in normalized_category(node_map[e['target']]['label']) and e['predicate'].lower().replace('_',' ')=='part of' for e in edges)
            result['no_inferred_hidden_posture']=not any(any(term in normalized_category(a) for term in ['lying','sitting','folded legs']) for a in left.get('attributes',[]))
            result['branch_part_whole_direction']=not any('tree'==normalized_category(node_map[e['source']]['label']) and
                'branch' in normalized_category(node_map[e['target']]['label']) and e['predicate'].lower().replace('_',' ')=='part of' for e in edges)
            heads=[n for n in nodes if normalized_category(n['label']) in {'head','giraffe head'}]
            owners={e['source']:e['target'] for e in edges if e['predicate'].lower().replace('_',' ')=='part of' and e['target'] in {left['id'],right['id']}}
            result['head_ownership_errors']=[n['id'] for n in heads if n['id'] in owners and owners[n['id']]!=(left['id'] if (n['box'][0]+n['box'][2])/2<.45 else right['id'])]
    if image_id=='000000000034':
        result['exactly_one_zebra']=sum(normalized_category(n['label'])=='zebra' for n in nodes)==1
        assertions=[a for n in nodes for a in n['attributes']]+[e['predicate'] for e in edges]
        result['no_inferred_eating']=not any(any(term in normalized_category(a) for term in ['eating','grazing','feeding']) for a in assertions)
    return result
