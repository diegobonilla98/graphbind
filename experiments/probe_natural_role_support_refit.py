"""Test whether actual holding-role examples improve reward for natural actor bindings."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import product
import json
from math import dist
from pathlib import Path
from types import SimpleNamespace

from PIL import Image, ImageDraw, ImageOps
import torch

from experiments.calibrate_relational_target import OUTPUT, SEED, SOURCE
from experiments.prepare_crossed_natural_roles import OUT as NATURAL, priority
from experiments.prepare_scoped_role_readout import scoped_graph
from experiments.probe_crossed_natural_roles import locked as crossed_panel
from experiments.probe_psg_spatial_factors import errors, residual_gram, weights
from experiments.probe_role_factor_support import shared_factors
from experiments.probe_scoped_role_readout import descriptors, normalized_targets
from experiments.probe_scoped_role_residual import subtract_crossfit_baseline
from experiments.probe_vcoco_actor_readout import DESTINATION as KNOWN_VCOCO, xyxy
from experiments.screen_vcoco_actor_candidates import OUT as VCOCO, REGISTRY, center, select_labels, source_boxes
from experiments.train_relational_residual import SETTINGS
from graphbind.graph_canonical import canonical_graph_json
from graphbind.image_data import atomic_json, image_sha256
from graphbind.latent_graph_lm import LatentGraphLM, registered_coco_pixels
from graphbind.relational_evaluation import family_interval, feature_for
from graphbind.relational_features import NativeFeatureContract, extract_native_features
from graphbind.schema import Edge, Node, SceneGraph

OUT = OUTPUT / 'natural_role_support_refit'
ITEMS = ('baseball bat', 'cup')
HELD = {'baseball bat': 5, 'cup': 2}
HOLDER, FOIL, ITEM = 'holder', 'foil', 'item'


def nominations(items=ITEMS, held_counts=HELD, excluded_families=()):
    ledger = json.loads((REGISTRY/'families.json').read_text())
    registered = json.loads((SOURCE/'selection.json').read_text())['splits']
    excluded = {r['source_group'] for rows in registered.values() for r in rows}
    prior = json.loads((VCOCO/'screen.json').read_text())['candidates']
    excluded.update(r['family'] for r in prior)
    excluded.update(excluded_families)
    actions = select_labels(VCOCO/'vcoco_trainval.json')
    annotated = {}
    for image,rows in actions.items():
        family = ledger.get(f'coco:{image}')
        if family is None or family['quarantined'] or family['split']!='train' or family['source_group'] in excluded:
            continue
        true = [(r['actor'],r['item']) for r in rows if r['label']==1 and r['item']>0]
        negatives = [r['actor'] for r in rows if r['label']==0]
        if true and negatives:
            annotated[image] = [(a,o,b) for (a,o),b in product(true,negatives) if len({a,b,o})==3]
    images,boxes,categories = source_boxes(VCOCO/'annotations_trainval2014.zip',set(annotated),
                                           {k for triples in annotated.values() for t in triples for k in t})
    source_rows = {}
    with (REGISTRY/'train.jsonl').open() as stream:
        for line in stream:
            r = json.loads(line)
            key = r['provenance'].get('canonical_image','')
            if key.startswith('coco:') and int(key[5:]) in annotated:
                source_rows.setdefault(int(key[5:]),r)
    selected = []
    families = set()
    for image,triples in sorted(annotated.items()):
        if image not in images or image not in source_rows:
            continue
        source = source_rows[image]
        meta = images[image]
        candidates = []
        for h,o,n in triples:
            if any(k not in boxes or boxes[k]['iscrowd'] or boxes[k]['image_id']!=image for k in (h,o,n)):
                continue
            if categories[boxes[o]['category_id']] not in items:
                continue
            good,obj,bad = (boxes[k]['bbox'] for k in (h,o,n))
            if min(obj[2:])<14 or min(good[2:]+bad[2:])<22:
                continue
            ratio = good[2]*good[3]/(bad[2]*bad[3])
            if not .35<=ratio<=2.85:
                continue
            d1,d2 = (dist(center(obj),center(candidate)) for candidate in (good,bad))
            gap = (d2-d1)/max(d1,d2,1.)
            candidates.append({'item_label':categories[boxes[o]['category_id']],'gap':gap,
                'box_annotations':{k:boxes[token] for k,token in ((HOLDER,h),(FOIL,n),(ITEM,o))}})
        family = source['source_group']
        if candidates and family not in families:
            families.add(family)
            best = min(candidates,key=lambda c:abs(c['gap']))
            selected.append(best | {'image_id':image,'family':family,'raw_path':source['image_path'],
                'hash':source['provenance']['image_sha256'],'size':(meta['width'],meta['height'])})
    for item in items:
        group = sorted([r for r in selected if r['item_label']==item],key=lambda r:(abs(r['gap']),r['image_id']))
        for i,r in enumerate(group):
            r['split'] = 'fresh' if i<held_counts[item] else 'fitting_candidate'
    return selected


def receipt(row):
    p = registered_coco_pixels(row['raw_path'],row['hash'],OUT/'pixels')
    return row | {'path':str(p)}


def render_review(rows, destination=OUT):
    for offset in range(0,len(rows),6):
        board = Image.new('RGB',(1440,780),'#eaeaea')
        pen = ImageDraw.Draw(board)
        for i,row in enumerate(rows[offset:offset+6]):
            x,y = (i%3)*480,(i//3)*390
            with Image.open(row['path']) as image:
                scaled = ImageOps.contain(image.convert('RGB'),(468,351))
            ink = ImageDraw.Draw(scaled)
            for role,color in ((HOLDER,'#05ef31'),(FOIL,'#ff5370'),(ITEM,'#4eedff')):
                box = xyxy(row['box_annotations'][role]['bbox'],row['size'])
                rect = [int(v*scaled.size[j%2]) for j,v in enumerate(box)]
                ink.rectangle(rect,outline=color,width=2)
                ink.text((rect[0]+1,rect[1]+1),role,fill=color,stroke_width=1,stroke_fill='black')
            board.paste(scaled,(x+5,y+27))
            pen.text((x+5,y+4),f'{row["image_id"]} | {row["item_label"]} | {row["split"]}',fill='black')
        board.save(destination/f'review_{offset//6+1:02}.jpg',quality=95)


def prepare():
    OUT.mkdir(exist_ok=False)
    selection = nominations()
    atomic_json(OUT/'precommit.json',{'candidates':selection,'source_sha256':{
        str(p):image_sha256(p) for p in (VCOCO/'vcoco_trainval.json',VCOCO/'annotations_trainval2014.zip',
        SOURCE/'selection.json',REGISTRY/'families.json',VCOCO/'screen.json')},
        'scope':'Nominate both role sources from explicit V-COCO hold annotations. Require a positive role for the '
                'cup or bat and an explicitly negative foil person. For the seven newly held nominations, '
                'select smallest absolute center-distance gap per item before visual review. Other families '
                'are fitting candidates subject to independently readable sole grip. Preserve all prior challenge families.'})
    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(receipt,selection))
    rows.sort(key=lambda r:(r['split']!='fresh',r['item_label'],r['image_id']))
    render_review(rows)
    atomic_json(OUT/'review_manifest.json',{'precommit_sha256':image_sha256(OUT/'precommit.json'),'cases':rows})
    return rows


def reviewed():
    manifest = OUT/'review_manifest.json'
    source = json.loads(manifest.read_text())
    approval = json.loads((OUT/'visual_decisions.json').read_text())
    if approval['contact_review_sha256'] != image_sha256(manifest):
        raise ValueError('The visual review no longer matches the locked registered pixels')
    decisions = {r['image_id']:r for r in approval['records']}
    if set(decisions) != {r['image_id'] for r in source['cases']}:
        raise ValueError('Every nomination needs a review decision')
    groups = defaultdict(list)
    metadata = {}
    for case in source['cases']:
        mark = decisions[case['image_id']]
        if not mark['accepted']:
            continue
        if image_sha256(Path(case['path'])) != case['hash']:
            raise ValueError('Reviewed source pixels changed')
        boxes = [xyxy(case['box_annotations'][k]['bbox'],case['size']) for k in (HOLDER,FOIL,ITEM)]
        nodes = [Node(id=f'p{i}',label='person',attributes=a,box=b)
                 for i,(a,b) in enumerate(zip(mark['actor_attributes'],boxes[:2],strict=True))]
        nodes.append(Node(id='object',label=case['item_label'],box=boxes[-1]))
        codes = [scoped_graph(SceneGraph(nodes=nodes,edges=[Edge(source=f'p{i}',target='object',predicate='holding')]),
                              case['size']) for i in (0,1)]
        if canonical_graph_json(codes[0]) == canonical_graph_json(codes[1]):
            raise ValueError('Reassigning the actor must change the observable graph')
        row = {'id':f'vcoco:{case["image_id"]}','source_group':case['family'],'graph':codes[0].model_dump(),
               'registered_pixels':case['path'],'provenance':{'dataset':'vcoco','image_sha256':case['hash']},
               'fit_role':'holding','held_item':case['item_label']}
        groups[case['split']].append((row,codes[1]))
        metadata[row['id']] = case
    return groups,metadata


def replacements(original, donors, metadata):
    removed = set()
    design = []
    for i,(donor,_) in enumerate(donors):
        source = 'psg' if donor['provenance']['dataset']=='psg' else ('gqa','psg')[i%2]
        target = donor['held_item']
        pool = [r for r in original if r['provenance']['dataset']==source and r['fit_role']=='holding'
                and r['source_group'] not in removed and target not in {n['label'] for n in r['graph']['nodes']}]
        if not pool:
            raise ValueError(f'No remaining original fitting {source} family in the holding stratum')
        # Preserve the number of actors and their relative scale of object placement as far as source allows.
        def match(row):
            people = sum(n['label'] in {'person','man','woman','boy','girl','child','player'}
                         for n in row['graph']['nodes'])
            return (abs(people-2),priority('role-support-replacement',row['id']))
        dropped = min(pool,key=match)
        removed.add(dropped['source_group'])
        design.append({'original':dropped['id'],'original_source':source,'donor':donor['id'],
                       'item':target,'center_distance_margin':metadata[donor['id']]['gap']})
    indices = [i for i,r in enumerate(original) if r['source_group'] not in removed]
    indices.extend(range(len(original),len(original)+len(donors)))
    if len(indices)!=len(original):
        raise ValueError('All decoder comparisons must use the same training size')
    return torch.tensor(indices),design


def support_counts(fit_graphs, held_codes):
    entries = []
    for row,actual,foil in held_codes:
        a,b = (descriptors(g,'interaction') for g in (actual,foil))
        factors = [term for term in sorted(a.keys()|b.keys(),key=repr)
                   if a.get(term)!=b.get(term) and term[0] in ('anchored_role','anchored_subject','attributed_role')]
        record = {'id':row['id'],'changes':len(factors),'details':[]}
        for term in factors:
            record['details'].append({'term':repr(term),'direction':'correct_only' if term in a else 'foil_only',
                                     'count':sum(term in g for g in fit_graphs)})
        entries.append(record)
    return entries


def graph_bank(graphs, fit):
    from experiments.probe_psg_spatial_factors import graph_kernel
    indices = fit.tolist()
    reordered = indices + sorted(set(range(len(graphs))) - set(indices))
    inverse = torch.argsort(torch.tensor(reordered))
    graphs = [graphs[i] for i in reordered]
    fit_count = len(indices)
    views = {'location':[descriptors(g,'location') for g in graphs]}
    for name,bound in (('unbound_interaction',False),('interaction',True)):
        views[name] = [shared_factors(g,bound) for g in graphs]
    views['legacy_bound'] = [descriptors(g,'interaction') for g in graphs]
    return {key:graph_kernel(facts[:fit_count],facts[fit_count:])[inverse][:,inverse] for key,facts in views.items()}


def fit_rows(kernel, fit, held, foils, target, rows, controls):
    folds = torch.tensor([int.from_bytes(sha256(r['source_group'].encode()).digest()[:4],'big')%4
                          for r in rows])
    location = kernel['location']
    alpha = controls['anchor_ridge']
    basis = weights(location,fit,held,alpha)
    counter = weights(location,fit,foils,alpha)
    if not torch.equal(basis,counter):
        raise ValueError('Actor foils changed the graph-only location readout')
    residual = subtract_crossfit_baseline(location,fit,folds,alpha)
    metrics = {'frozen_location':(errors(basis,target,fit,held),errors(counter,target,fit,held))}
    for key in ('unbound_interaction','interaction','legacy_bound'):
        hp = controls['scopes']['interaction' if key=='legacy_bound' else key]
        gram = kernel[key]
        gain = hp['residual_amplitude']
        coeff = basis+gain*(weights(gram,fit,held,hp['alpha'])@residual)
        cf = counter+gain*(weights(gram,fit,foils,hp['alpha'])@residual)
        metrics[key] = errors(coeff,target,fit,held),errors(cf,target,fit,held)
    return metrics


def summarize(rows, score):
    groups = defaultdict(list)
    for i,r in enumerate(rows):
        base = r['baseline']
        actual,foil = score[0][i].item(),score[1][i].item()
        margin = foil-actual
        groups[r['panel']].append(r | {'gain':base-actual,'actual':actual,'foil':foil,'margin':margin,
                                      'rank':.5 if abs(margin)<=1e-10 else float(margin>0),
                                      'n':1})
    return {k:{'records':p,'counts':[sum(r['rank']==n for r in p) for n in (1,.5,0)],
               'fve':family_interval(p,'gain','baseline',SEED,4000),
               'margin':family_interval(p,'margin','baseline',SEED,4000)}
            for k,p in groups.items()}


def collect(rows):
    folder = OUT/'native_features'
    folder.mkdir(exist_ok=True)
    if all((folder/(r['provenance']['image_sha256']+'.pt')).exists() for r in rows):
        return
    config = json.loads(SETTINGS.read_text())
    contract = NativeFeatureContract()
    service = LatentGraphLM(contract.model_id,contract.revision,max_pixels=contract.image_side**2,
                             local_model_path=config['local_model_path'])
    for i,row in enumerate(rows):
        f = folder/(row['provenance']['image_sha256']+'.pt')
        if not f.exists():
            pack = extract_native_features(service,Path(row['registered_pixels']),contract)
            if pack.image_sha256 != row['provenance']['image_sha256']:
                raise ValueError('Extracted feature bytes differ from the registered photo')
            pack.save(f)
        atomic_json(OUT/'state.json',{'stage':'feature_extraction','done':i+1,'total':len(rows)})


def run(*, destination=OUT, alternate_donors=None):
    if (destination/'result.json').exists():
        raise ValueError('Keep completed natural refit scores immutable')
    original_panel,_,_ = crossed_panel()
    hard_panel,_,_ = crossed_panel(NATURAL/'hard_geometry')
    known_manifest = json.loads((KNOWN_VCOCO/'protocol.json').read_text())
    known_result = json.loads((KNOWN_VCOCO/'result.json').read_text())['scores']
    groups,metadata = reviewed()
    original = original_panel.train
    donors = groups['fitting_candidate']
    if len(donors)!=6 or len(groups['fresh'])!=7:
        raise ValueError('The registered donor and held panel no longer match visual review')
    if alternate_donors is not None:
        donors, extra_metadata = alternate_donors
        metadata.update(extra_metadata)
    held_panels = {'known_vcoco':list(zip(known_manifest['held_rows'],
                  [SceneGraph.model_validate(g) for g in known_manifest['foils']],strict=True)),
                   'fresh_vcoco':groups['fresh'],
                   'prior_crossed':list(zip(original_panel.transfer,original_panel.foils,strict=True))+
                                   list(zip(hard_panel.transfer,hard_panel.foils,strict=True))}
    held_info = [(name,r,f) for name,entries in held_panels.items() for r,f in entries]
    rows = original + [r for r,_ in donors] + [r for _,r,_ in held_info]
    for value in (lambda r:r['source_group'],lambda r:r['provenance']['image_sha256']):
        if len({value(r) for r in rows}) != len(rows):
            raise ValueError('Training and evaluation require one registered image per family')
    n, d = len(original),len(donors)
    graphs = [SceneGraph.model_validate(r['graph']) for r in rows] + [f for _,_,f in held_info]
    false_graphs = graphs[:n] + [f for _,f in donors] + graphs[n+d:]
    fit_index, design = replacements(original,donors,metadata)
    fits = {'original':torch.arange(n),'support_true':fit_index,'support_swapped':fit_index}
    atomic_json(destination/'fit_protocol.json',{'source_sha256':image_sha256(Path(__file__)),
        'visual_sha256':image_sha256(OUT/'visual_decisions.json'),'replacements':design,
        'panel_ids':{k:[r['id'] for r,_ in v] for k,v in held_panels.items()},
        'donor_scope':('Source-matched PSG holding replacements with visual review' if alternate_donors is not None
                       else 'V-COCO positives and explicit negatives with source-alternating holding replacements'),
        'scope':'Original 256-family readout and two 256-family refits using identical donor photos. '
        'One refit retains the visual holding edges and the other reassigns them to the reviewed alternative actor. '
        'Actor-blind inputs, native targets, original TRAIN mean/variance, and selected hyperparameters '
        'are fixed. Known and existing crossed panels are diagnostic. Seven new V-COCO evaluation families '
        'were locked before photos or feature scores and stay disjoint from the refits.'})
    kernels = {name:graph_bank(false_graphs if name=='support_swapped' else graphs,fit)
               for name,fit in fits.items()}
    for key in ('location','unbound_interaction'):
        if not torch.equal(kernels['support_true'][key],kernels['support_swapped'][key]):
            raise ValueError('The swapped donor role changed a location or actor-blind input')
    if torch.equal(kernels['support_true']['interaction'],kernels['support_swapped']['interaction']):
        raise ValueError('Donor role differences are absent from the bound readout')
    counts = {}
    for name,idx in fits.items():
        bank = false_graphs if name=='support_swapped' else graphs
        counts[name] = support_counts([descriptors(bank[i],'interaction') for i in idx.tolist()],
                                      [(r,SceneGraph.model_validate(r['graph']),f) for _,r,f in held_info])
    atomic_json(destination/'role_feature_counts.json',counts)

    local = [r for r in rows if r['provenance']['dataset']=='vcoco']
    collect(local)
    locked_cache = NATURAL/'hard_geometry'/'scored'/'held_qwen_levels.pt'
    extra = torch.load(locked_cache, map_location='cpu', weights_only=True)
    if set(extra['sha256']) != {r['provenance']['image_sha256'] for r in hard_panel.transfer}:
        raise ValueError('Hard geometry activation cache has different registered photos')
    hard_values = dict(zip(extra['sha256'],extra['levels'],strict=True))

    def read(row,directory,contract):
        digest = row['provenance']['image_sha256']
        if digest in hard_values:
            if extra['native_contract'] != contract.fingerprint():
                raise ValueError('Hard geometry cache uses a different frozen activation contract')
            contract.validate(hard_values[digest])
            return SimpleNamespace(levels=hard_values[digest])
        return feature_for(row,OUT if row['provenance']['dataset']=='vcoco' else directory,contract)

    values, native_contract = normalized_targets(rows,n,read_features=read)
    held,foils = torch.arange(n+d,len(rows)),torch.arange(len(rows),len(graphs))
    results = {}
    max_replay = 0.
    for target_name,features in values.items():
        atomic_json(destination/'state.json',{'stage':'scoring','target':target_name})
        gram = residual_gram(features)
        metadata_rows = [{'panel':name,'family':r['source_group'],'id':r['id'],
                          'baseline':gram[i,i].item()} for i,(name,r,_) in enumerate(held_info,start=n+d)]
        computed = {name:fit_rows(kernels[name],fit,held,foils,gram,rows,known_result[target_name])
                    for name,fit in fits.items()}
        for branch in ('frozen_location','unbound_interaction'):
            if not all(torch.equal(a,b) for a,b in zip(computed['support_true'][branch],
                       computed['support_swapped'][branch],strict=True)):
                raise ValueError('Identical blind design did not yield exactly identical scores')
        for key in ('interaction','unbound_interaction'):
            old = known_result[target_name]['scopes'][key]['roles']
            for pos,r in enumerate(old):
                actual,foil = (v[pos].item() for v in computed['original'][key])
                max_replay=max(max_replay,abs(actual-r['actual_error']),abs(foil-r['foil_error']))
        metrics = {name:{key:summarize(metadata_rows,score) for key,score in branch.items()}
                   for name,branch in computed.items()}
        contrasts = defaultdict(dict)
        for key in ('interaction','legacy_bound'):
            for label,a,b,ab,bb in (('true_vs_original','support_true','original',key,key),
                     ('true_vs_swapped','support_true','support_swapped',key,key),
                     ('true_vs_blind','support_true','support_true',key,'unbound_interaction')):
                group = defaultdict(list)
                for row,ae,be,af,bf in zip(metadata_rows,computed[a][ab][0],computed[b][bb][0],
                                           computed[a][ab][1],computed[b][bb][1],strict=True):
                    group[row['panel']].append(row|{'gain':float(be-ae),'margin_gain':float((af-ae)-(bf-be))})
                contrasts[key][label] = {name:{m:family_interval(data,m,'baseline',SEED,4000)
                                              for m in ('gain','margin_gain')} for name,data in group.items()}
        results[target_name] = {'arms':metrics,'contrasts':contrasts}
    if max_replay > 2e-7:
        raise ValueError(f'The original held V-COCO precision replay differs by {max_replay:.4g}')
    result = {'native_contract':native_contract,'original_scores_max_absolute_replay_error':max_replay,
              'supports_share_exact_blind_readouts':True,'panels':{k:len(v) for k,v in held_panels.items()},
              'targets':results}
    atomic_json(destination/'result.json',result)
    atomic_json(destination/'state.json',{'stage':'complete'})


if __name__=='__main__':
    torch.set_num_threads(6)
    run()
