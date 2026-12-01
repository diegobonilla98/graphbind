"""Test full-feature selection among image-only two-object graph proposals."""
from collections import Counter
import json
from pathlib import Path
from string import ascii_uppercase

import torch

from experiments.calibrate_relational_target import SEED
from experiments.probe_whatsup_edge_exploration import (
    CHOICES, EDGE_QUESTION, coalesce, letter_ids, next_letter_logits, probabilities,
)
from experiments.probe_whatsup_free_graph import PROMPT, SCHEMA, TOKEN_CAP, parse
from experiments.probe_whatsup_joint import OUT as MATCHED, SOURCE, TabletopDecoder, photo_graph, rank_hash
from experiments.probe_whatsup_spatial import RECIPROCAL, reciprocal_graph
from experiments.train_relational_residual import SETTINGS
from graphbind.graph_canonical import canonical_graph_json
from graphbind.image_data import atomic_json, image_sha256
from graphbind.latent_graph_lm import GraphSampleError, LatentGraphLM
from graphbind.relational_evaluation import family_interval
from graphbind.relational_features import NativeFeatureContract, extract_native_features
from graphbind.schema import SceneGraph

OUT = SOURCE / 'inventory_search'
OPEN_SAMPLES = 4
OPEN_TEMPERATURE = 1.05
BEAM = 4
MENU = ('This photo contains two foreground physical objects on a tabletop. Ignore the table and '
        'background. Use the following category menu. ')
FIRST = 'Choose the category of one of those objects, the one you can identify most clearly.'
SECOND = ('One of the objects has already been identified as {label}. Choose the category of the other '
          'physical object. Choose {label} again only if there are two separate objects of that category.')


def lock_panels() -> tuple[list[dict], dict[str, list[dict]], list[str]]:
    original = json.loads((MATCHED / 'protocol.json').read_text())
    prior = [json.loads((SOURCE / p / 'protocol.json').read_text())
             for p in ('edge_exploration', 'edge_exploration_replication')]
    used = {r['family'] for run in prior for group in ('fit', 'train', 'fresh_held', 'known_challenge')
            for r in run[group]}
    free = json.loads((SOURCE / 'free_graph' / 'protocol.json').read_text())
    used |= {r['family'] for r in original['held'] + original['qualification'] + free['held']}
    families = set(original['reserved_held_families']) - used
    registry = json.loads((SOURCE / 'protocol.json').read_text())['rows']
    fresh = [r | {'cache_index': i} for i,r in enumerate(registry)
             if r['subset'] == 'clevr' and r['family'] in families]
    challenge = prior[0]['known_challenge']
    fit = original['fit']
    panels = {'fresh': fresh, 'known_challenge': challenge}
    if len(families) != 5 or len(fresh) != 20 or len(challenge) != 12 or len(fit) != 240:
        raise ValueError('The locked fit and development panels changed')
    if {r['family'] for r in fit} & {r['family'] for r in fresh + challenge}:
        raise ValueError('Held and fit families overlap')
    vocabulary = sorted({label for r in fit for label in (r['moving_label'], r['anchor_label'])})
    if len(vocabulary) > len(ascii_uppercase):
        raise ValueError('The native letter menu has too many labels')
    return fit, panels, vocabulary


def menu_tokens(controller, count):
    tokenizer = controller.processor.tokenizer
    tokens = [tokenizer.encode(letter, add_special_tokens=False) for letter in ascii_uppercase[:count]]
    if any(len(ids) != 1 for ids in tokens) or len({ids[0] for ids in tokens}) != count:
        raise ValueError('Every option requires a unique native token')
    return torch.tensor([ids[0] for ids in tokens], device=controller.device)


def menu_probability(controller, latents, token_ids, prompt):
    context = controller.retask(latents, prompt)
    tensors = {k: v.to(controller.device) for k, v in context.tensors.items()}
    with controller.cached_vision(context):
        model = controller.model
        hidden = model.model(**tensors, pixel_values=torch.zeros(1, device=controller.device),
                             use_cache=False, return_dict=True).last_hidden_state[0, -1]
        logits = model.lm_head(hidden)[token_ids].float()
    if controller.last_vision_cache_calls != 1 or not torch.isfinite(logits).all():
        raise ValueError('Each choice must read the frozen image tensor once')
    return logits.double().softmax(0).cpu()


def pair_probabilities(labels, first, second):
    ordered = first[:, None] * second
    result = {}
    for i, label in enumerate(labels):
        for j in range(i, len(labels)):
            value = ordered[i, j] + ordered[j, i] if i != j else ordered[i, i]
            result[tuple(sorted((label, labels[j])))] = float(value)
    if abs(sum(result.values()) - 1.) > 1e-9:
        raise ValueError('Canonical inventory probability must sum to one')
    return result


def menu_inventory(controller, latents, vocabulary, row):
    labels = sorted(vocabulary, key=lambda x: rank_hash('menu:' + row['sha256'], x))
    ids = menu_tokens(controller, len(labels))
    options = '\n'.join(f'{letter}: {label}' for letter, label in zip(ascii_uppercase, labels))
    suffix = f'\n{options}\nAnswer with one letter from the menu.'
    first = menu_probability(controller, latents, ids, MENU + FIRST + suffix)
    second = torch.stack([menu_probability(controller, latents, ids, MENU + SECOND.format(label=x) + suffix)
                          for x in labels])
    pairs = pair_probabilities(labels, first, second)
    return {'menu_order': labels, 'first': first.tolist(), 'second': second.tolist(),
            'pairs': dict(sorted(pairs.items(), key=lambda x: (-x[1], x[0])))}


def inventory(graph):
    return tuple(sorted(n.label for n in graph.nodes))


def open_inventory(controller, latents, row):
    context = controller.retask(latents, PROMPT)
    attempts, draws, greedy = [], [], None
    for i in range(OPEN_SAMPLES + 1):
        seed = int(rank_hash('draw:' + str(i), row['sha256'])[:12], 16)
        torch.manual_seed(seed)
        attempt = {'greedy': i == 0, 'seed': seed}
        try:
            raw,tokens = controller.generate_text(context, sample=i != 0, temperature=OPEN_TEMPERATURE,
                chunk_tokens=TOKEN_CAP, token_budget=TOKEN_CAP, output_schema=SCHEMA)
            graph = parse(raw)
            pair = inventory(graph)
            attempt.update(raw=raw, tokens=tokens.tolist(), graph=canonical_graph_json(graph), inventory=pair)
            if i == 0:
                greedy = pair
            else:
                draws.append(pair)
        except (GraphSampleError, ValueError, TypeError) as error:
            attempt.update(error=str(error), raw=controller.last_generation.get('text'),
                           tokens=controller.last_generation.get('tokens', torch.empty(0, dtype=torch.long)).tolist())
        attempts.append(attempt)
    frequency = Counter(draws)
    ranked = sorted(frequency, key=lambda pair: (-frequency[pair], pair))
    beam = list(dict.fromkeys(([greedy] if greedy is not None else []) + ranked))[:BEAM]
    return attempts, greedy, beam


def graph_costs(controller, latents, decoder, head, proposals, actual, contrary):
    ids = letter_ids(controller)
    candidates = {}
    for first,second in proposals:
        graphs, mapping = coalesce([reciprocal_graph(first, second, direction) for direction in CHOICES])
        context = controller.retask(latents, EDGE_QUESTION.format(first=first, second=second))
        p = probabilities(next_letter_logits(controller, context, ids, False), mapping, explore=False).tolist()
        terms = decoder.terms(graphs)
        costs = decoder.loss(terms, head, actual).tolist()
        placebo = decoder.loss(terms, head, contrary).tolist()
        for g, prob, cost, wrong in zip(graphs, p, costs, placebo, strict=True):
            candidates[canonical_graph_json(g)] = {'inventory': (first, second), 'edge_mass': prob,
                                                     'loss': cost, 'wrong_activation_loss': wrong}
    return candidates


def measure(controller, spec, cache, decoder, head, row, opposite, vocabulary):
    record = extract_native_features(controller, SOURCE / 'pixels' / row['name'], spec)
    feature = cache['targets'][row['cache_index']]
    if record.image_sha256 != row['sha256'] or not torch.equal(record.levels, feature):
        raise ValueError(f'Parser activation differs from the reconstruction target for {row["name"]}')
    actual = feature.to(controller.device, torch.float32)
    contrary = cache['targets'][opposite['cache_index']].to(controller.device, torch.float32)
    attempts, greedy, open_beam = open_inventory(controller, record.latents, row)
    menu = menu_inventory(controller, record.latents, vocabulary, row)
    menu_pairs = menu.pop('pairs')
    menu_beam = list(menu_pairs)[:BEAM]
    candidates = graph_costs(controller, record.latents, decoder, head,
                             list(dict.fromkeys(open_beam + menu_beam)), actual, contrary)
    for candidate in candidates.values():
        candidate['menu_graph_prior'] = candidate['edge_mass'] * menu_pairs.get(candidate['inventory'], 0.)

    def choose(pairs, score, inverse=False):
        candidates_in_beam = [k for k,v in candidates.items() if v['inventory'] in pairs]
        return ((max if inverse else min)(candidates_in_beam, key=lambda k: candidates[k][score])
                if candidates_in_beam else None)

    if 'graph' in attempts[0] and attempts[0]['graph'] not in candidates:
        raise ValueError('The original open graph is outside the declared graph space')
    choices = {'open_original': attempts[0].get('graph'), 'open_one': choose([greedy], 'edge_mass', True),
               'open_search': choose(open_beam, 'loss'), 'open_wrong_target': choose(open_beam, 'wrong_activation_loss'),
               'menu_one': choose(menu_beam[:1], 'edge_mass', True),
               'menu_prior': choose(menu_beam, 'menu_graph_prior', True),
               'menu_search': choose(menu_beam, 'loss'),
               'menu_wrong_target': choose(menu_beam, 'wrong_activation_loss')}
    truth = photo_graph(row)
    truth_code = canonical_graph_json(truth)
    gold = inventory(truth)
    baseline = decoder.baseline(actual)
    arms = {}
    for name, key in choices.items():
        pick = candidates.get(key, {})
        cost = pick.get('loss', baseline)
        arms[name] = {'graph': key, 'loss': cost, 'gain': baseline - cost, 'exact': key == truth_code,
                      'inventory_exact': pick.get('inventory') == gold}
    return {'name': row['name'], 'family': row['family'], 'truth': truth_code, 'baseline': baseline,
            'opposite': opposite['name'], 'open_attempts': attempts, 'open_beam': open_beam, 'menu': menu,
            'all_menu_pairs': [{'inventory': labels, 'mass': p} for labels,p in menu_pairs.items()],
            'menu_beam': menu_beam, 'candidates': candidates, 'arms': arms,
            'open_gold_inventory_allowed': gold in open_beam, 'menu_gold_inventory_allowed': gold in menu_beam,
            'gold_inventory_menu_rank': next((i+1 for i,p in enumerate(menu_pairs) if p == gold), None)}


def panel_summary(records):
    totals, contrasts = {}, {}
    for name in records[0]['arms']:
        vals = [{'family': r['family'], 'base': r['baseline'], **r['arms'][name]} for r in records]
        totals[name] = {'n': len(vals), 'exact': sum(v['exact'] for v in vals),
                        'exact_inventory': sum(v['inventory_exact'] for v in vals),
                        'fve': family_interval(vals, 'gain', 'base', SEED, 3000)}
    for a,b in [('open_one','open_search'), ('open_original','open_search'), ('open_search','menu_search'),
                ('menu_one','menu_search'), ('menu_prior','menu_search'), ('menu_wrong_target','menu_search')]:
        vals = [{'family': r['family'], 'base': r['baseline'], 'n': 1,
                 'gain': r['arms'][b]['gain'] - r['arms'][a]['gain'],
                 'exact': int(r['arms'][b]['exact']) - int(r['arms'][a]['exact'])} for r in records]
        contrasts[b + '_vs_' + a] = {'fve': family_interval(vals, 'gain', 'base', SEED, 3000),
                                     'exact': family_interval(vals, 'exact', 'n', SEED, 3000)}
    return {'arms': totals, 'paired': contrasts,
            'open_beam_inventory_coverage': sum(r['open_gold_inventory_allowed'] for r in records),
            'menu_beam_inventory_coverage': sum(r['menu_gold_inventory_allowed'] for r in records),
            'menu_all_inventory_coverage': sum(r['gold_inventory_menu_rank'] is not None for r in records),
            'open_distinct_inventories': [len(r['open_beam']) for r in records]}


@torch.inference_mode()
def run():
    OUT.mkdir(exist_ok=False)
    fit, panels, vocabulary = lock_panels()
    spec = NativeFeatureContract()
    cache_path = SOURCE / 'qwen_native.pt'
    digest = json.loads((SOURCE / 'qwen_native_extraction.json').read_text())['sha256']
    if image_sha256(cache_path) != digest:
        raise ValueError('Frozen target cache differs from its recorded hash')
    cache = torch.load(cache_path, map_location='cpu', weights_only=True, mmap=True)
    if cache['contract'] != spec.fingerprint() or any(cache['sha256'][r['cache_index']] != r['sha256']
            for r in fit + sum(panels.values(), [])):
        raise ValueError('Fit and scoring records disagree with the registered feature cache')
    atomic_json(OUT / 'protocol.json', {'decoder_fit': fit, 'panels': panels, 'fit_only_menu': vocabulary,
        'cache_sha256': digest, 'source_sha256': image_sha256(Path(__file__)), 'menu_instructions': [MENU,FIRST,SECOND],
        'open_samples': OPEN_SAMPLES, 'open_temperature': OPEN_TEMPERATURE, 'inventory_beam': BEAM,
        'scope': 'Image-only proposals from frozen Qwen. Menu uses every TRAIN inventory category in deterministic '
                 'image-dependent random order and marginalizes both generation orders. Open uses greedy plus '
                 'four draws, with the same four-inventory limit. Both use the frozen edge model and full-tensor '
                 'ridge fit. The decoder receives only canonical graph JSON. Reconstruction selector observes the '
                 'input activation and picks lowest-error graph. The control selects with the actual opposite-layout '
                 'sibling activation and scores on the original target. Truth is used for metrics and control pairing.'})
    cfg = json.loads(SETTINGS.read_text())
    controller = LatentGraphLM(spec.model_id, spec.revision, max_pixels=spec.image_side**2,
                                local_model_path=cfg['local_model_path'])
    decoder = TabletopDecoder(fit, cache['targets'][[r['cache_index'] for r in fit]], controller.device)
    head = torch.zeros((5, decoder.size), device=controller.device)
    results = {}
    for panel, rows in panels.items():
        lookup = {(r['family'], r['predicate']): r for r in rows}
        predictions = []
        for row in rows:
            opposite = lookup[row['family'], RECIPROCAL[row['predicate']]]
            predictions.append(measure(controller, spec, cache, decoder, head, row, opposite, vocabulary))
            atomic_json(OUT / f'{panel}_predictions.json', predictions)
            atomic_json(OUT / 'state.json', {'stage': panel, 'completed': len(predictions), 'total': len(rows)})
        results[panel] = panel_summary(predictions)
    atomic_json(OUT / 'result.json', results)
    atomic_json(OUT / 'state.json', {'stage': 'complete'})
    return results


if __name__ == '__main__':
    run()
