"""Test a graph-anchored actor correction while retaining the full native target."""
from functools import lru_cache
import json
import re
import time

import torch

from experiments.probe_genoa_location_residual import MUG, PILLOW, load
from experiments.probe_phase_matched_handover import ci
from experiments.probe_phase_matched_residual import blind_weights
from experiments.probe_physical_handover import grams, symbol_views
from graphbind.image_data import atomic_json
from graphbind.relational_features import NativeFeatureContract
from graphbind.schema import SceneGraph

OUTPUT = MUG.parent/'anchored_decoder'
CONTRACT = NativeFeatureContract()
RADIUS = 2
GRID = 12


def graph_conditions(graph: SceneGraph, image_size: tuple[int, int]):
    fields = symbol_views(graph)
    node = {n.id:n for n in graph.nodes}
    place = next(e for e in graph.edges if e.predicate=='located in')
    band = re.fullmatch(r'image horizontal band (\d+) of 12, vertical band (\d+) of 4',node[place.target].label)
    if band is None:
        raise ValueError('The actor correction requires an explicit location symbol')
    width,height = image_size
    edge = CONTRACT.image_side
    if min(width,height)<=0:
        raise ValueError('The fixed image-layout dimensions must be positive')
    resized = (edge,round(height*edge/width)) if width>=height else (round(width*edge/height),edge)
    x,y = (int(s)-1 for s in band.groups())
    if not 0<=x<GRID or not 0<=y<4:
        raise ValueError('The location lies outside the declared graph grid')
    native_x,native_y = (int((round((edge-length)/2)+fraction*length)/(edge/GRID))
                          for length,fraction in zip(resized,((x+.5)/GRID,(y+.5)/4),strict=True))
    if min(native_x,native_y)<RADIUS or max(native_x,native_y)>=GRID-RADIUS:
        raise ValueError('A declared contact window goes outside the native activation grid')
    return fields, (slice(native_y-RADIUS,native_y+RADIUS+1),slice(native_x-RADIUS,native_x+RADIUS+1))


class AnchoredPanel:
    def __init__(self, rows, raw):
        sizes = {tuple(row['size_px']) for row in rows}
        if len(sizes)!=1:
            raise ValueError('Graph decoding requires one fixed input layout per panel')
        size, = sizes
        self.fields,self.windows = zip(*(graph_conditions(SceneGraph.model_validate_json(row['graph']),size)
                                         for row in rows),strict=True)
        if raw.shape!=(len(rows),len(CONTRACT.levels),CONTRACT.tokens,CONTRACT.channels):
            raise ValueError('The actor correction must retain every level and cell in the original native tensor')
        self.rows = rows
        self.groups = tuple(sorted({r['family'] for r in rows}))
        self.group_rows = {group:tuple(i for i,row in enumerate(rows) if row['family']==group) for group in self.groups}
        for group,indices in self.group_rows.items():
            indexed = {(rows[i]['position'],rows[i]['holder']) for i in indices}
            if len(indexed)!=len(indices) or any((phase,side) not in indexed for phase,_ in indexed for side in ('left','right')):
                raise ValueError(f'Actor evaluation in {group} requires both actual holders at each selected phase')
        self.sign = [1. if ('holder side','right') in field['bound'] else -1. for field in self.fields]
        if any(side!=(1. if row['holder']=='right' else -1.) for side,row in zip(self.sign,rows,strict=True)):
            raise ValueError('The supplied holding edge conflicts with the locked holder')
        self.values = raw.float().to('cuda').reshape(len(rows),len(CONTRACT.levels),GRID,GRID,CONTRACT.channels)
        self.gram = grams(raw)
        self.signed_blind_residual = lru_cache(maxsize=144)(self._signed_blind_residual)

    def donor_ids(self, donors):
        return [i for group in donors for i in self.group_rows[group]]

    def blind_prediction(self, query, donors):
        ids = self.donor_ids(donors)
        coefficients = blind_weights(self.fields,ids,query).to(self.values.device,self.values.dtype)
        return (coefficients@self.values[ids].flatten(1)).view(len(query),*self.values.shape[1:])

    def scale_for(self, donors):
        ids = self.donor_ids(donors)
        sub = self.gram[:,ids][:,:,ids]
        std = (sub.diagonal(dim1=1,dim2=2).mean(1)-sub.mean((1,2))).sqrt()
        if not (std>0).all():
            raise ValueError('Fitting families must have positive variance at every frozen level')
        return std.to(self.values.device,self.values.dtype).reshape(len(CONTRACT.levels),1,1,1)

    def pairs(self, query):
        index = {(self.rows[k]['position'],self.rows[k]['holder']):j for j,k in enumerate(query)}
        return [(phase,index[phase,'left'],index[phase,'right']) for phase,_ in sorted(index)[::2]]

    def placed(self, query, template):
        x = torch.zeros_like(self.values[list(query)])
        for j,i in enumerate(query):
            y0,x0 = self.windows[i]
            x[j,:,y0,x0] = template*(self.sign[i]/2)
        return x

    def _signed_blind_residual(self, group, donors):
        query = self.group_rows[group]
        delta = self.values[list(query)]-self.blind_prediction(query,donors)
        cuts = []
        for j,i in enumerate(query):
            y0,x0 = self.windows[i]
            cuts.append(delta[j,:,y0,x0]*self.sign[i])
        return torch.stack(cuts)

    def estimate(self, donors):
        bank = [self.signed_blind_residual(group,tuple(x for x in donors if x!=group)) for group in donors]
        return 2*torch.cat(bank).mean(0)

    def fit(self, donors):
        dot,length = 0.,0.
        for valid in donors:
            inner = tuple(x for x in donors if x!=valid)
            query = self.group_rows[valid]
            residual = self.values[list(query)]-self.blind_prediction(query,inner)
            proposals = self.placed(query,self.estimate(inner))
            scale = self.scale_for(inner)
            for _,a,b in self.pairs(query):
                direction = (proposals[b]-proposals[a])/scale
                actual = (residual[b]-residual[a])/scale
                dot += float((direction*actual).mean())
                length += float(direction.square().mean())
        amplitude = max(0.,min(1.,dot/max(length,1e-12)))
        return self.estimate(donors)*amplitude, {'amplitude':amplitude,'dot':dot,'energy':length,'donor_groups':donors}

    def score(self, held, donors, template):
        if held in donors:
            raise ValueError('The held group cannot provide the mean, scales or actor-blind baseline')
        query = self.group_rows[held]
        rows = self.rows
        observed = self.values[list(query)]
        blind = self.blind_prediction(query,donors)
        correction = self.placed(query,template.to(self.values.device,self.values.dtype))
        scale = self.scale_for(donors)
        mean = self.values[self.donor_ids(donors)].mean(0)
        observed_energy = ((observed-mean)/scale).square().flatten(1).mean(1)
        base_error = ((observed-blind)/scale).square().flatten(1).mean(1)
        bound_error = ((observed-blind-correction)/scale).square().flatten(1).mean(1)
        swapped_error = ((observed-blind+correction)/scale).square().flatten(1).mean(1)
        scores,pairs = [],[]
        for j,i in enumerate(query):
            scores.append({'family':held,'sha256':rows[i]['sha256'],'position':rows[i]['position'],'holder':rows[i]['holder'],
                           'baseline':float(observed_energy[j]),'blind_error':float(base_error[j]),
                           'bound_fve':float(observed_energy[j]-bound_error[j]),
                           'gain':float(base_error[j]-bound_error[j]),'foil_gain':float(swapped_error[j]-bound_error[j])})
        for phase,a,b in self.pairs(query):
            actual = (observed[b]-observed[a])/scale
            predicted = (blind[b]-blind[a])/scale
            bound = predicted+(correction[b]-correction[a])/scale
            pairs.append({'family':held,'position':phase,'baseline':float(actual.square().mean()),
                          'gain':float(((actual-predicted).square()-(actual-bound).square()).mean()),
                          'paired_fve':float((actual.square()-(actual-bound).square()).mean())})
        return scores,pairs


def summary(scores, pairs):
    return {'absolute_fve':ci(scores,'bound_fve','baseline'),'vs_blind':ci(scores,'gain','baseline'),
            'vs_swapped':ci(scores,'foil_gain','baseline'),'paired_fve':ci(pairs,'paired_fve','baseline'),
            'paired_vs_blind':ci(pairs,'gain','baseline'),'image_scores':scores,'pair_scores':pairs}


def evaluate(rows, raw):
    started = time.monotonic()
    panel = AnchoredPanel(rows,raw)
    score_records,pair_records,fit_records = [],[],[]
    for held in panel.groups:
        donors = tuple(x for x in panel.groups if x!=held)
        template,fit = panel.fit(donors)
        scores,pairs = panel.score(held,donors,template)
        score_records.extend(scores)
        pair_records.extend(pairs)
        fit_records.append({'family':held,**fit})
    panel.signed_blind_residual.cache_clear()
    return summary(score_records,pair_records) | {'fits':fit_records,'seconds':time.monotonic()-started}


def run():
    OUTPUT.mkdir(exist_ok=False)
    panels = {name:load(path) for name,path in (('mug',MUG),('pillow',PILLOW))}
    rows = [r | {'position':f'{name}:{r["position"]}'} for name,panel in panels.items() for r in panel[0]]
    near = {(family,f'{name}:{phase}') for name,panel in panels.items() for family,phase in panel[2]}
    raw = torch.cat([panel[1]['native_full'] for panel in panels.values()])
    prior_path = MUG.parent/'location_residual'/'result.json'
    prior = json.loads(prior_path.read_text())['panels']['combined']['native_full']
    torch.backends.cuda.matmul.allow_tf32 = False
    subsets = {'all':list(range(len(rows))),'near':[i for i,r in enumerate(rows) if (r['family'],r['position']) in near]}
    results = {'scope':'A learned 5-by-5 correction is centered on the readable graph location and embedded in the '
                       'unchanged full image activation. Both items in a held pair stay out of every fitting step. '
                       'Location alone defines the window, and only the actor edge changes the sign. A frozen '
                       'actor-blind decoder stays shared, with amplitude calibrated on paired errors in inner folds.'}
    for subset,indices in subsets.items():
        results[subset] = evaluate([rows[i] for i in indices],raw[indices])
        previous = prior['all_frames' if subset=='all' else 'near']['raw_direction']['absolute_errors']
        audited = {(r['family'],r['position'],r['holder']):r for r in previous}
        deviations = []
        for row in results[subset]['image_scores']:
            old = audited[row['family'],row['position'],row['holder']]
            deviations.append(max(abs(row['blind_error']-old['errors']['blind']),abs(row['baseline']-old['baseline'])))
        if len(deviations)!=len(audited) or max(deviations)>8e-6:
            raise ValueError('Direct full-tensor scoring failed to reproduce the earlier matched baseline')
        results[subset]['max_matched_baseline_delta'] = max(deviations)
        atomic_json(OUTPUT/'progress.json',{'latest_completed':subset,'scores':results})
    atomic_json(OUTPUT/'result.json',results)
    return results


if __name__=='__main__':
    torch.set_num_threads(8)
    scores = run()
    print(json.dumps({s:{name:scores[s][name] for name in ('absolute_fve','vs_blind','vs_swapped','paired_fve','paired_vs_blind')}
                       for s in ('all','near')},indent=2))
