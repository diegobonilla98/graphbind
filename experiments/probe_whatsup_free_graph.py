"""Audit graph generation from pixels on the photographed spatial positive control."""
from collections import Counter, defaultdict
from hashlib import sha256
from html import escape
import json
from pathlib import Path
import re

import torch

from experiments.calibrate_relational_target import SEED
from experiments.probe_psg_spatial_factors import errors, graph_kernel, weights
from experiments.probe_whatsup_spatial import (
    ALPHA, OUT as SPATIAL, RECIPROCAL, gram, reciprocal_graph, symbols,
)
from experiments.train_relational_residual import SETTINGS
from graphbind.graph_canonical import canonical_graph_json
from graphbind.image_data import atomic_json, image_sha256
from graphbind.latent_graph_lm import GraphSampleError, LatentGraphLM
from graphbind.relational_evaluation import family_interval
from graphbind.relational_features import NativeFeatureContract, extract_native_features

OUT = SPATIAL/'free_graph'
TOKEN_CAP = 112
TEMPERATURE = .7
PROMPT = (
    'Look at this photograph of a tabletop. Describe the two foreground physical objects as a directed graph. '
    'Ignore the table and the background. Name the two objects with short category nouns, without adjectives. '
    'Add one clear relative position fact. The relation must be one of '
    'left_of, right_of, in-front_of, behind. Use front and behind for depth relative to the camera. '
    'Use the keys first and second to name the two nodes, and refer to them with those keys. '
    'Return only compact JSON of the form {"nodes":{"first":"first category","second":"second category"},'
    '"edge":{"source":"first","predicate":"predicate","target":"second"}}. '
    'You can choose either endpoint order. Both endpoints must be present and distinct.'
)
ASSISTED = 'The two foreground objects to consider are {first} and {second}. Keep those names.'
STYLE = {'greedy':(False,False),'sample0':(True,False),'sample1':(True,False),'given_inventory':(False,True)}
ALIASES = {
    'baseball cap':'cap','baseball hat':'cap','hat':'cap','cap hat':'cap',
    'remote control':'remote','tv remote':'remote','remote controller':'remote',
    'mobile phone':'phone','cell phone':'phone','cellphone':'phone','smartphone':'phone',
    'soda can':'can','beverage can':'can','aluminum can':'can','tin can':'can','drink can':'can',
    'headset':'headphones','pair of headphones':'headphones',
    'masking tape':'tape','duct tape':'tape','roll of tape':'tape','tape roll':'tape',
    'pair of scissors':'scissors','scissor':'scissors','pair of sunglasses':'sunglasses',
    'coffee mug':'mug','coffee cup':'mug','paper cup':'cup','plastic cup':'cup',
    'dinner plate':'plate','dining plate':'plate','dish':'plate','saucer':'plate',
    'notebook':'book','hardcover book':'book','hardback book':'book','flower stem':'flower',
    'tealight candle':'candle','tea light':'candle',
}
COLOR = re.compile(r'^(?:(?:a|an|the|small|large|white|black|red|green|blue|yellow|orange|pink|gray|grey|purple|silver) )+')
LABEL = {'type':'string','minLength':1,'maxLength':48}
ENDPOINT = {'type':'string','enum':['first','second']}
SCHEMA = {'type':'object','required':['nodes','edge'],'additionalProperties':False,
          'properties':{
              'nodes':{'type':'object','required':['first','second'],'additionalProperties':False,
                       'properties':{'first':LABEL,'second':LABEL}},
              'edge':{'type':'object','required':['source','predicate','target'],'additionalProperties':False,
                      'properties':{'source':ENDPOINT,'predicate':{'type':'string','enum':list(RECIPROCAL)},
                                    'target':ENDPOINT}}}}


def selected(rows: list[dict]) -> list[dict]:
    by_fold = defaultdict(set)
    for r in rows:
        by_fold[r['moving_label_fold']].add(r['family'])
    families = set()
    for fold,options in sorted(by_fold.items()):
        ordered = sorted(options,key=lambda k:sha256(f'{SEED}:spatial-free-graph:{k}'.encode()).digest())
        families.update(ordered[:3 if fold<2 else 2])
    return [r for r in rows if r['family'] in families]


def name(value: str) -> str:
    normalized = COLOR.sub('',re.sub(r'[^a-z0-9]+',' ',value.casefold()).strip())
    if not normalized:
        raise ValueError('Empty node category after normalization')
    return ALIASES.get(normalized,normalized)


def parse(text: str):
    obj = json.loads(text)
    if not isinstance(obj,dict) or set(obj)!={'nodes','edge'}:
        raise ValueError('Graph requires nodes and one edge')
    labels,edge = obj['nodes'],obj['edge']
    if (not isinstance(labels,dict) or set(labels)!={'first','second'}
            or any(not isinstance(s,str) for s in labels.values())):
        raise ValueError('Graph requires exactly two textual categories')
    if not isinstance(edge,dict) or set(edge)!={'source','predicate','target'}:
        raise ValueError('Graph requires one named directed edge')
    i,predicate,j = (edge[key] for key in ('source','predicate','target'))
    if {i,j}!={'first','second'} or predicate not in RECIPROCAL:
        raise ValueError('Invalid endpoints or predicate')
    return reciprocal_graph(name(labels[i]),name(labels[j]),predicate)


def run():
    OUT.mkdir(exist_ok=False)
    src = SPATIAL/'protocol.json'
    registered = json.loads(src.read_text())['rows']
    rows = [r | {'target_index':i} for i,r in enumerate(registered) if r['subset']=='clevr']
    held = selected(rows)
    spec = NativeFeatureContract()
    cache_path = SPATIAL/'qwen_native.pt'
    target_proof = json.loads((SPATIAL/'qwen_native_extraction.json').read_text())
    if image_sha256(cache_path)!=target_proof['sha256']:
        raise ValueError('The frozen decoder target cache differs from its recorded bytes')
    cache = torch.load(cache_path,map_location='cpu',weights_only=True,mmap=True)
    if cache['sha256']!=[r['sha256'] for r in registered] or cache['contract']!=spec.fingerprint():
        raise ValueError('The frozen target cache does not match the locked photographs and native contract')
    lock = OUT/'protocol.json'
    atomic_json(lock,{'source_sha256':image_sha256(src),'target_cache_sha256':target_proof['sha256'],
        'native_contract':spec.fingerprint(),'held':held,'prompt':PROMPT,'assisted_prompt_extra':ASSISTED,
        'styles':STYLE,'temperature':TEMPERATURE,'token_max':TOKEN_CAP,'aliases':ALIASES,
        'leading_label_normalization':COLOR.pattern,'schema':SCHEMA,
        'scope':'Frozen image-only Qwen, constrained to the staged tabletop scope of two nodes and one edge. '
                'Inventory assistance is a separate arm. The graph-only decoder receives only emitted labels '
                'and relationships. Add the inverse fact by symmetry. Fit in the original five moving-label '
                'folds and give invalid generations the fixed fold-mean error. Whole quartets stay together. '
                'Evaluate all sampled attempts and the prior supplied-graph comparison.'})
    settings = json.loads(SETTINGS.read_text())
    model = LatentGraphLM(spec.model_id,spec.revision,max_pixels=spec.image_side**2,
                         local_model_path=settings['local_model_path'])
    attempts = []
    for i,r in enumerate(held):
        path = SPATIAL/'pixels'/r['name']
        record = extract_native_features(model,path,spec)
        if record.image_sha256!=r['sha256'] or not torch.equal(record.levels,cache['targets'][r['target_index']]):
            raise ValueError(f'The parser inputs differ from the decoder target bytes at {path.name}')
        expected = reciprocal_graph(r['moving_label'],r['anchor_label'],r['predicate'])
        labels = sorted([r['moving_label'],r['anchor_label']])
        for j,(arm,(sample,assisted)) in enumerate(STYLE.items()):
            text = PROMPT
            if assisted:
                if i%2:
                    labels.reverse()
                text += ' '+ASSISTED.format(first=labels[0],second=labels[1])
            latents = model.retask(record.latents,text)
            seed = SEED+4*i+j
            torch.manual_seed(seed)
            out = {'name':r['name'],'family':r['family'],'arm':arm,'seed':seed,'complete':False}
            try:
                raw,tokens = model.generate_text(latents,sample=sample,temperature=TEMPERATURE,
                    chunk_tokens=TOKEN_CAP,token_budget=TOKEN_CAP,output_schema=SCHEMA)
                out.update(raw=raw,tokens=tokens.tolist())
                graph = parse(raw)
                code = canonical_graph_json(graph)
                out.update(complete=True,graph=graph.model_dump(),canonical=code,
                    inventory=Counter(n.label for n in graph.nodes)==Counter(n.label for n in expected.nodes),
                    exact=code==canonical_graph_json(expected))
            except (GraphSampleError,ValueError,TypeError) as error:
                out.update(failure=str(error),raw=model.last_generation.get('text'),
                           tokens=model.last_generation.get('tokens',torch.empty(0,dtype=torch.long)).tolist())
            attempts.append(out)
        atomic_json(OUT/'attempts.json',attempts)
        atomic_json(OUT/'state.json',{'stage':'generating','photos':i+1,'total_photos':len(held)})
    del model
    torch.cuda.empty_cache()
    evaluate(rows,held,cache,attempts)
    atomic_json(OUT/'state.json',{'stage':'complete','photos':len(held),'attempts':len(attempts)})


def evaluate(rows,held,cache,attempts):
    from graphbind.schema import SceneGraph

    target = gram(cache['targets'][[r['target_index'] for r in rows]])
    source = [reciprocal_graph(r['moving_label'],r['anchor_label'],r['predicate']) for r in rows]
    index = {r['name']:i for i,r in enumerate(rows)}
    branches = ('bound_edge','symmetric_endpoint')
    symbols_source = {branch:[symbols(g,branch) for g in source] for branch in branches}
    result = {}
    greedy = {(r['name'],r['arm']):r for r in attempts}
    foil_names = {(r['family'],r['predicate']):r['name'] for r in rows}
    for fold in sorted({r['moving_label_fold'] for r in held}):
        fit = torch.tensor([i for i,r in enumerate(rows) if r['moving_label_fold']!=fold])
        cases = [r for r in held if r['moving_label_fold']==fold]
        query = torch.tensor([index[r['name']] for r in cases])
        names = {r['name'] for r in cases}
        candidate = [a for a in attempts if a['complete'] and a['name'] in names]
        predicted = [SceneGraph.model_validate(a['graph']) for a in candidate]
        banks = {branch:graph_kernel([symbols_source[branch][i] for i in fit.tolist()],
                                     [symbols_source[branch][i] for i in query.tolist()]
                                     +[symbols(g,branch) for g in predicted]) for branch in branches}
        local_fit = torch.arange(len(fit))
        local_oracle = len(fit)+torch.arange(len(query))
        by_candidate = {(a['name'],a['arm']):i+len(fit)+len(query) for i,a in enumerate(candidate)}
        baseline = errors(torch.full((len(query),len(fit)),1/len(fit),dtype=torch.float64),target,fit,query)
        oracle = errors(weights(banks['bound_edge'],local_fit,local_oracle,ALPHA),target,fit,query)
        for r,i,base,perfect in zip(cases,query.tolist(),baseline.tolist(),oracle.tolist(),strict=True):
            row = {'name':r['name'],'family':r['family'],'fold':fold,'baseline':base,'oracle_loss':perfect,'arms':{}}
            foil = foil_names[r['family'],RECIPROCAL[r['predicate']]]
            groups = [(arm,r['name'],arm) for arm in STYLE]+[('opposite_photo',foil,'greedy')]
            for arm,photo,key in groups:
                pred = greedy[photo,key]
                c = by_candidate.get((photo,key))
                losses = {}
                for branch,bank in banks.items():
                    loss = base
                    if c is not None:
                        w = weights(bank,local_fit,torch.tensor([c]),ALPHA)
                        loss = float(errors(w,target,fit,torch.tensor([i]))[0])
                    losses[branch] = loss
                row['arms'][arm] = {'loss':losses['bound_edge'],'symmetric_loss':losses['symmetric_endpoint'],
                    'complete':pred['complete'],
                    'inventory':pred.get('inventory',False),
                    'exact':pred.get('exact',False) if photo==r['name'] else bool(
                        pred.get('canonical')==canonical_graph_json(source[i])),'source_image':photo}
            result[r['name']] = row
    output = {}
    records = list(result.values())
    aggregation = {a:[a] for a in (*STYLE,'opposite_photo')} | {'sampled':['sample0','sample1']}
    for label,arms in aggregation.items():
        subset = [{'family':r['family'],'base':r['baseline'],'fve':r['baseline']-r['arms'][a]['loss'],
                   'vs_symmetric':r['arms'][a]['symmetric_loss']-r['arms'][a]['loss'],
                   'oracle_fve':r['baseline']-r['oracle_loss'],
                   'complete':r['arms'][a]['complete'],'inventory':r['arms'][a]['inventory'],'exact':r['arms'][a]['exact']}
                  for r in records for a in arms]
        output[label] = {'attempts':len(subset),'fve':family_interval(subset,'fve','base',SEED,5000),
            'vs_symmetric':family_interval(subset,'vs_symmetric','base',SEED,5000),
            'oracle_fve':family_interval(subset,'oracle_fve','base',SEED,5000),
            **{k:sum(r[k] for r in subset) for k in ('complete','inventory','exact')}}
    options = []
    for r in records:
        proposals = [r['arms'][arm] for arm in ('sample0','sample1')]
        a,b = (greedy[r['name'],arm] for arm in ('sample0','sample1'))
        distinct = all(p['complete'] for p in proposals) and a['canonical']!=b['canonical']
        mixed = bool(distinct and a.get('exact')!=b.get('exact'))
        correct_wins = mixed and min(proposals,key=lambda p:p['loss'])['exact'] and proposals[0]['loss']!=proposals[1]['loss']
        options.append({'name':r['name'],'family':r['family'],'distinct_valid':distinct,
                        'both_valid':all(p['complete'] for p in proposals),'exact_available':any(p['exact'] for p in proposals),
                        'mixed_exact':mixed,'correct_preferred':bool(correct_wins)})
    counts = {k:sum(r[k] for r in options) for k in ('distinct_valid','both_valid','exact_available',
                                                    'mixed_exact','correct_preferred')}
    comparisons = [{'family':r['family'],'baseline':r['baseline'],
                    'gain':r['arms']['opposite_photo']['loss']-r['arms']['greedy']['loss']} for r in records]
    atomic_json(OUT/'result.json',{'summary':output,'per_photo':records,'sample_options':counts,
        'sample_option_records':options,
        'correct_image_vs_opposite_photo_fve':family_interval(comparisons,'gain','baseline',SEED,5000)})


def replay():
    source = SPATIAL/'protocol.json'
    spec = NativeFeatureContract()
    locked = json.loads((OUT/'protocol.json').read_text())
    target_path = SPATIAL/'qwen_native.pt'
    if locked['source_sha256']!=image_sha256(source) or locked['target_cache_sha256']!=image_sha256(target_path):
        raise ValueError('Locked source or feature target changed before replay')
    registered = json.loads(source.read_text())['rows']
    rows = [r | {'target_index':i} for i,r in enumerate(registered) if r['subset']=='clevr']
    cache = torch.load(target_path,map_location='cpu',weights_only=True,mmap=True)
    if cache['contract']!=spec.fingerprint() or cache['sha256']!=[r['sha256'] for r in registered]:
        raise ValueError('The replay uses a different feature contract or image order')
    attempts = json.loads((OUT/'attempts.json').read_text())
    expected = {(r['name'],arm) for r in locked['held'] for arm in STYLE}
    if len(attempts)!=len(expected) or {(r['name'],r['arm']) for r in attempts}!=expected:
        raise ValueError('A planned output is missing from the completed generation')
    evaluate(rows,locked['held'],cache,attempts)
    prediction_review(locked['held'],attempts)


def prediction_review(rows, attempts):
    lookup = {(a['name'],a['arm']):a for a in attempts}
    content = []
    for r in rows:
        filename = escape(r['name'],quote=True)
        truth = escape(f"{r['moving_label']} {r['predicate']} {r['anchor_label']}")
        entries = []
        for arm in STYLE:
            a = lookup[r['name'],arm]
            status = 'Exact' if a.get('exact') else 'Graph mismatch' if a['complete'] else 'Incomplete or invalid'
            raw = escape(a.get('raw') or '')
            entries.append(f'<h3>{escape(arm)} · {status}</h3><pre>{raw}</pre>')
        content.append(f'<section><img loading="lazy" src="../pixels/{filename}" alt="{truth}">'
                       f'<div><h2>{truth}</h2>{"".join(entries)}</div></section>')
    (OUT/'prediction_review.html').write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<title>Tabletop graph review</title><style>'
        'body{font:16px system-ui;max-width:1000px;margin:2rem auto;padding:0 1rem}'
        'section{display:grid;grid-template-columns:minmax(180px,38%) 1fr;gap:1.3rem;'
        'align-items:start;border-top:1px solid #ccc;padding:1rem 0}'
        'img{width:100%;height:auto}h2{margin-top:0}h3{font-size:1rem}'
        'pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f4f4f4;padding:.7rem}'
        '@media(max-width:600px){section{grid-template-columns:1fr}}</style>'
        '<h1>Tabletop graph review</h1><p>What’s Up captured photographs, source relation and raw '
        'outputs from frozen Qwen. Greedy and sampled outputs receive the image and a common prompt. '
        'The given-inventory arm also receives both object categories.</p>'
        +''.join(content)+'</html>')


if __name__=='__main__':
    torch.set_num_threads(8)
    run()
