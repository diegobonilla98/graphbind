"""Measure how TRAIN moving-role support affects full-feature graph selection."""
from collections import Counter, defaultdict
import json
from pathlib import Path

import torch

from experiments.calibrate_relational_target import SEED
from experiments.probe_whatsup_centered_readout import Ridge, read_gram
from experiments.probe_whatsup_joint import SOURCE, photo_graph, rank_hash
from experiments.probe_whatsup_spatial import symbols
from graphbind.image_data import atomic_json, image_sha256
from graphbind.relational_evaluation import family_interval
from graphbind.schema import SceneGraph

INPUT = SOURCE / 'inventory_search'
OUT = SOURCE / 'inventory_search_readout' / 'mover_support'


def replace_fit(protocol):
    fit = protocol['decoder_fit']
    registry = json.loads((SOURCE/'protocol.json').read_text())['rows']
    held = {r['family'] for rows in protocol['panels'].values() for r in rows}
    fit_families = {r['family'] for r in fit}
    donors = defaultdict(list)
    for i,row in enumerate(registry):
        if row['subset']=='clevr' and row['moving_label']=='bowl' and row['family'] not in held|fit_families:
            donors[row['family']].append(row|{'cache_index':i})
    available = defaultdict(set)
    for r in fit:
        if r['anchor_label']!='bowl':
            available[r['anchor_label']].add(r['family'])
    removed, additions, replacements = set(), [], []
    for family,rows in sorted(donors.items()):
        if len(rows)!=4:
            raise ValueError('Each bowl training donor must have a complete quartet')
        anchor = rows[0]['anchor_label']
        options = available[anchor] - removed
        missing = min(options,key=lambda key:rank_hash('replace-bowl-support:'+anchor,key))
        removed.add(missing)
        additions.extend(rows)
        replacements.append({'old':missing,'new':family,'anchor':anchor})
    changed = [r for r in fit if r['family'] not in removed]+additions
    if len(changed)!=len(fit) or Counter(r['anchor_label'] for r in changed)!=Counter(r['anchor_label'] for r in fit):
        raise ValueError('Replacement compare requires equal fit size and identical anchor counts')
    if len(donors)!=8 or fit_families & held or any(r['family'] in held for r in changed):
        raise ValueError('An evaluation family entered fitting or the donor design changed')
    vocabulary = lambda rows: {r[k] for r in rows for k in ('moving_label','anchor_label')}
    if vocabulary(fit)!=vocabulary(changed):
        raise ValueError('Replacement changed the decoder category vocabulary')
    return fit,changed,replacements


def run():
    torch.set_num_threads(6)
    if json.loads((INPUT/'state.json').read_text())['stage']!='complete':
        raise ValueError('The full inventory run must finish first')
    protocol = json.loads((INPUT/'protocol.json').read_text())
    original, supported, replacements = replace_fit(protocol)
    panels = {k:json.loads((INPUT/f'{k}_predictions.json').read_text()) for k in protocol['panels']}
    all_ = list({r['sha256']:r for r in [*original,*supported,*sum(protocol['panels'].values(),[])]}.values())
    order = {r['name']:i for i,r in enumerate(all_)}
    cache_path = SOURCE/'qwen_native.pt'
    digest = image_sha256(cache_path)
    if digest != protocol['cache_sha256']:
        raise ValueError('Frozen target tensor checksum changed')
    cache = torch.load(cache_path, map_location='cpu',mmap=True,weights_only=True)
    if any(cache['sha256'][r['cache_index']]!=r['sha256'] for r in all_):
        raise ValueError('Feature cache and registered pixel identity disagree')
    OUT.mkdir(parents=True,exist_ok=False)
    atomic_json(OUT/'protocol.json',{'source_sha256':image_sha256(Path(__file__)), 'cache_sha256':digest,
        'changes':replacements,'original_fit':original,'matched_support_fit':supported,
        'scope':'Replace eight TRAIN quartets with eight disjoint bowl-moving quartets of the same anchor categories. '
        'Both frozen ridge arms use 240 fit photos, the same graph features, regularization, candidate lists and common '
        'original TRAIN mean/variance for scoring. Follow-up prompted by errors on the inspected fresh development panel.'})
    G = read_gram(cache['targets'],[r['cache_index'] for r in all_])
    fixed = torch.tensor([order[r['name']] for r in original])
    base_gram = G[fixed[:,None],fixed]
    scale = base_gram.diag().mean() - base_gram.mean()
    readers={}
    for name,fit in [('original',original),('matched_support',supported)]:
        ix = torch.tensor([order[r['name']] for r in fit])
        readers[name] = Ridge([symbols(photo_graph(r),'bound_edge') for r in fit],True),ix,G[ix[:,None],ix]
    results={}
    max_baseline_error=0.
    for panel,rows in panels.items():
        scored=[]
        for row in rows:
            target=order[row['name']]
            base=float((base_gram.mean()-2*G[fixed,target].mean()+G[target,target])/scale)
            candidates={code:d for code,d in row['candidates'].items() if d['inventory'] in row['menu_beam']}
            codes=list(candidates)
            symbolic=[symbols(SceneGraph.model_validate_json(g),'bound_edge') for g in codes]
            choices={}
            for name,(model,ix,gram) in readers.items():
                w=model.coefficients(symbolic)
                err=((w*(w@gram)).sum(1)-2*w@G[ix,target]+G[target,target])/scale
                best=int(err.argmin())
                if name=='original':
                    max_baseline_error=max(max_baseline_error,max(abs(float(v)-candidates[k]['loss']) for k,v in zip(codes,err,strict=True)))
                choices[name] = {'graph':codes[best],'loss':float(err[best]),'gain':base-float(err[best]),
                                 'exact':codes[best]==row['truth'],'costs':err.tolist()}
            scored.append({'name':row['name'],'family':row['family'],'baseline':base,'graphs':codes,'n':1,'choices':choices,
                           'fve_gain':choices['matched_support']['gain']-choices['original']['gain'],
                           'exact_delta':int(choices['matched_support']['exact'])-int(choices['original']['exact'])})
        metrics={}
        for arm in readers:
            values=[{'family':r['family'],'base':r['baseline'],**r['choices'][arm]} for r in scored]
            metrics[arm]={'exact':sum(r['exact'] for r in values),'n':len(values),'fve':family_interval(values,'gain','base',SEED,3000)}
        results[panel]=metrics|{'paired_fve_gain':family_interval(scored,'fve_gain','baseline',SEED,3000),
                               'paired_exact_delta':family_interval(scored,'exact_delta','n',SEED,3000)}
        atomic_json(OUT/f'{panel}_scores.json',scored)
    if max_baseline_error > 1e-5:
        raise ValueError(f'The original graph ridge did not replay within scale tolerance: {max_baseline_error}')
    result={'panels':results,'replay_max_cost_error':max_baseline_error}
    atomic_json(OUT/'result.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    run()
