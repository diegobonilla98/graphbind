from pathlib import Path
import json
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from experiments.probe_graph_reconstruction_ridge import latent_diagnostic
from experiments.train_graph_feature_probe import prepare
from graphbind.image_data import atomic_json

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'runs/reconstruction_research_20261103'


def report_research():
    OUTPUT.mkdir(exist_ok=True)
    summaries = {}
    figure = Figure(figsize=(13, 8))
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, 2)
    for revision, prefix in [('v12', 'initial'), ('v13', 'staged')]:
        directory = ROOT / 'runs' / f'graph_feature_probe_20261103_{revision}'
        results = json.loads((directory / 'result.json').read_text())['results']
        summaries[revision] = {}
        for kind, row in [('pooled', 0), ('spatial', 1)]:
            for view, color in [('full', '#3767ae'), ('nodes', '#c97924')]:
                name = f'{kind}_{view}'
                records = [json.loads(line) for line in (directory / name / 'metrics.jsonl').read_text().splitlines()]
                best = max(records, key=lambda r: r['validation']['correct']['fve'])
                summaries[revision][name] = {'final': results[name], 'best_epoch': best['epoch'],
                    'best_validation_fve': best['validation']['correct']['fve']}
                epochs = [r['epoch'] for r in records]
                style = '--' if prefix == 'initial' else '-'
                axes[row, 0].plot(epochs, [1 - r['training_normalized_mse'] for r in records], color=color, linestyle=style, label=f'{prefix}, {view}')
                axes[row, 1].plot(epochs, [r['validation']['correct']['fve'] for r in records], color=color, linestyle=style, label=f'{prefix}, {view}')
    for row, kind in enumerate(['Pooled feature target', '4×4 spatial feature target']):
        for col, split in enumerate(['Training', 'Validation']):
            ax = axes[row, col]
            ax.set_title(f'{kind} — {split}')
            ax.set_xlabel('Epoch')
            ax.set_ylabel('Variance explained relative to training mean')
            ax.yaxis.set_major_formatter(PercentFormatter(1.))
            ax.axhline(0, color='#777777', linewidth=.7)
            ax.grid(alpha=.2)
            ax.legend(fontsize=8)
    figure.suptitle('Supplied-graph decoder probe: 96 train / 24 validation records; image parser unchanged')
    figure.tight_layout()
    figure.savefig(OUTPUT / 'learning_curves.png', dpi=150)
    settings = json.loads((ROOT / 'configs/graph_feature_probe_staged.json').read_text())
    train, _, vocabulary, semantics = prepare(settings)
    latent = latent_diagnostic(settings, [train[i] for i in range(len(train))], vocabulary, semantics)
    ridge = json.loads((ROOT / 'runs/graph_reconstruction_ridge_20261103/result.json').read_text())
    report = {'neural_decoders': summaries, 'staged_latent_diagnostic': latent, 'ridge_controls': ridge,
        'correlated_policy_gpu': json.loads((ROOT / 'runs/order_policy_validation_20261103/result.json').read_text()),
        'scope': 'Bounded source-graph decoder and synthetic-policy diagnostics. Neither target comparison nor decoder fit establishes real-image graph fidelity. Validation is a development cohort, not a final benchmark.'}
    atomic_json(OUTPUT / 'summary.json', report)
    print(json.dumps(latent, indent=2))
    return report


if __name__ == '__main__':
    report_research()
