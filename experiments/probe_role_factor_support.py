"""Test category-independent graph factors when observed role conjunctions are sparse."""
from collections import defaultdict
import json
from math import sqrt

import torch

from experiments.calibrate_relational_target import OUTPUT
from experiments.prepare_scoped_role_readout import LOCATION, REGIONS, ROLES
from experiments.probe_contextual_role_replication import locked_panel
from experiments.probe_contextual_role_target import graph_inputs, panels
from experiments.probe_psg_spatial_factors import graph_kernel
from experiments.probe_scoped_role_readout import descriptors, scoped_kernels
from experiments.probe_vision_encoder_capacity import OUT as CAPACITY
from experiments.probe_vision_encoder_transfer import BRANCHES, MODELS, OUT as ENCODERS, evaluate
from graphbind.image_data import atomic_json, image_sha256


OUT = OUTPUT/'role_factor_support'


def shared_factors(graph, bound):
    nodes = {node.id:node.label for node in graph.nodes}
    positions = {e.source:divmod(REGIONS.index(nodes[e.target]),3)
                 for e in graph.edges if e.predicate==LOCATION}
    roles = [e for e in graph.edges if e.predicate in ROLES]
    factors = defaultdict(float)
    for edge in roles:
        actors = ([edge.source] if bound else [key for key,label in nodes.items() if label==nodes[edge.source]])
        mass = 1/(sqrt(len(roles))*len(actors))
        for actor in actors:
            site = positions.get(actor,())
            item = positions.get(edge.target,())
            offset = tuple(a-b for a,b in zip(site,item,strict=True)) if site and item else ()
            factors['subject site',edge.predicate,site] += mass
            factors['subject relative to item',edge.predicate,offset] += mass
    return descriptors(graph,'unbound_interaction') | dict(factors)


def build(panel):
    graphs,foils = graph_inputs(panel)
    count = len(panel.train)
    original = scoped_kernels(graphs,foils,count,scopes=BRANCHES)
    revised = {'location':original['location']}
    for branch,bound in (('unbound_interaction',False),('interaction',True)):
        facts = [shared_factors(g,bound) for g in graphs+foils]
        revised[branch] = graph_kernel(facts[:count],facts[count:])
    positions = [count+i for i in panel.role_positions]
    foil_positions = list(range(len(graphs),len(graphs)+len(foils)))
    if not torch.equal(revised['unbound_interaction'][positions,:count],
                       revised['unbound_interaction'][foil_positions,:count]):
        raise ValueError('Actor-blind factors change when the same-label actor is switched')
    report = []
    for i,j in zip(positions,foil_positions,strict=True):
        first,second = graphs[i],foils[j-len(graphs)]
        report.append({'id':panel.rows[i]['id'],
            'legacy_same_full_descriptor':descriptors(first,'interaction')==descriptors(second,'interaction'),
            'legacy_fit_kernel_delta':float((original['interaction'][i,:count]-original['interaction'][j,:count]).abs().max()),
            'factorized_fit_kernel_delta':float((revised['interaction'][i,:count]-revised['interaction'][j,:count]).abs().max())})
    return revised,report


def run():
    OUT.mkdir(exist_ok=False)
    controlled = next(panels())
    natural,protocol = locked_panel()
    cohorts = [controlled,natural]
    banks = {}
    audit = {}
    for panel in cohorts:
        banks[panel.name],audit[panel.name] = build(panel)
    encoders = {key:ENCODERS/key/'patch_targets.pt' for key in MODELS}
    encoders['dinov3_7b'] = CAPACITY/'patch_targets.pt'
    atomic_json(OUT/'protocol.json',{'panels':{p.name:image_sha256(p.manifest) for p in cohorts},
        'patch_caches':{key:image_sha256(v) for key,v in encoders.items()},'foil_projection_audit':audit,
        'scope':'Both residual arms share original actor-blind graph descriptors. Add two predicate factors '
                'computed from readable location symbols. Bound uses the named actor, blind averages the same '
                'factors over all same-category actors. Scope, baseline decoder, tensor, resolution, held images '
                'and regularization grid are fixed. This is a follow-up on previously inspected natural families.'})
    results = {}
    for model,source in encoders.items():
        bank = torch.load(source,map_location='cpu',weights_only=True,mmap=True)
        index = {key:i for i,key in enumerate(bank['sha256'])}
        scores = {}
        for panel in (cohorts if model!='dinov3_7b' else [natural]):
            ids = [index[r['provenance']['image_sha256']] for r in panel.rows]
            scores[panel.name] = evaluate(panel,bank['targets'][ids],protocol,banks[panel.name])
        results[model] = scores
        atomic_json(OUT/f'{model}.json',scores)
    atomic_json(OUT/'result.json',{'scores':results,'foil_projection_audit':audit})


if __name__=='__main__':
    torch.set_num_threads(8)
    run()
