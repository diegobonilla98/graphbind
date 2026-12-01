import hashlib
import torch
from torch import Tensor


def initialize_ridge_readout(features: Tensor, targets: Tensor, families: list[str],
                             alphas: tuple[float, ...] = (.01, .1, 1., 10.)) -> tuple[Tensor, Tensor, dict]:
    if features.ndim != 2 or targets.ndim != 2 or len(features) != len(targets) or len(families) != len(features):
        raise ValueError('Readout initialization requires aligned graph features, targets and source families')
    if not alphas or min(alphas) <= 0 or not torch.isfinite(features).all() or not torch.isfinite(targets).all():
        raise ValueError('Ridge initialization requires finite features and positive penalties')
    x, y = features.detach().cpu().double(), targets.detach().cpu().double()
    folds = torch.tensor([int.from_bytes(hashlib.sha256(f.encode()).digest()[:4], 'big') % 4 for f in families])
    if len(folds.unique()) < 2:
        raise ValueError('Readout penalty selection needs at least two training-family folds')
    def fit(a, b, alpha):
        mx, my = a.mean(0), b.mean(0)
        centered = a - mx
        kernel = centered @ centered.T
        penalty = alpha * kernel.diagonal().mean().clamp_min(1e-12)
        dual = torch.linalg.solve(kernel + penalty * torch.eye(len(a), dtype=a.dtype), b - my)
        weight = centered.T @ dual
        return weight, my - mx @ weight
    validation = {}
    for alpha in alphas:
        error, baseline = 0., 0.
        for fold in folds.unique():
            fit_rows, test_rows = folds != fold, folds == fold
            weight, bias = fit(x[fit_rows], y[fit_rows], alpha)
            error += float((x[test_rows] @ weight + bias - y[test_rows]).square().sum())
            baseline += float((y[test_rows] - y[fit_rows].mean(0)).square().sum())
        validation[alpha] = 1 - error / max(baseline, 1e-12)
    alpha = max(validation, key=validation.get)
    weight, bias = fit(x, y, alpha)
    train_error = (x @ weight + bias - y).square().sum()
    baseline = (y - y.mean(0)).square().sum().clamp_min(1e-12)
    return weight.T.float(), bias.float(), {'alpha': alpha, 'training_family_cv_fve': validation,
        'initial_training_fve': float(1 - train_error / baseline), 'scope': 'Training-family CV only; no validation targets enter the readout fit or penalty selection'}
