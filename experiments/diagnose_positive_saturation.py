from pathlib import Path
import json
import math
import torch
import torch.nn.functional as F
from graphbind.image_data import atomic_json
from graphbind.partial_pretraining import bernoulli_prior_kl

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'runs/pretraining_pilot_20261103_v1/preflight/saturation.json'
STEPS = 600
PROBABILITY = .005


def diagnose():
    torch.set_num_threads(1)
    results = []
    for shared in [True, False]:
        for regularized in [False, True]:
            logits = torch.nn.Parameter(torch.full((1 if shared else 2,), math.log(PROBABILITY / (1 - PROBABILITY))))
            optimizer = torch.optim.Adam([logits], lr=.05)
            for _ in range(STEPS):
                optimizer.zero_grad(set_to_none=True)
                known = logits[0]
                unknown = logits[0] if shared else logits[1]
                supervision = 2 * F.softplus(-known)
                prior = .05 * 255 / 4 * bernoulli_prior_kl(unknown, PROBABILITY) if regularized else logits.sum() * 0
                loss = supervision + prior
                loss.backward()
                optimizer.step()
            results.append({'shared_bias': shared, 'objective': 'positive_with_symbol_prior' if regularized else 'positive_only',
                'annotated_positive_probability': float(logits[0].detach().sigmoid()),
                'unannotated_probability': float((logits[0] if shared else logits[1]).detach().sigmoid()),
                'supervised_negative_count': 0})
    bad = next(r for r in results if r['shared_bias'] and r['objective'] == 'positive_only')
    fixed = next(r for r in results if r['shared_bias'] and r['objective'] == 'positive_with_symbol_prior')
    if bad['unannotated_probability'] < .9 or fixed['unannotated_probability'] >= .5:
        raise ValueError('Controlled saturation diagnostic did not behave as expected')
    report = {'results': results, 'steps': STEPS, 'unknown_probability_prior': PROBABILITY,
        'scope': 'CPU shared/separate logit-bias optimization, not a visual accuracy benchmark',
        'interpretation': 'Positive-only shared bias saturates unannotated outputs. The prior discourages that shortcut; a shared bias then also loses positive recall. Separate conditional scores can learn positives while leaving unknowns near the prior. This does not establish real-image calibration.'}
    atomic_json(OUTPUT, report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    diagnose()
