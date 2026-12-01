# GraphBind

**Can a small, editable scene graph retain enough visual structure to rebuild a vision model's internal representation?**

GraphBind is a research codebase for testing that question. An image is encoded into frozen visual features, a parser converts those features into a discrete graph, and a graph-only decoder tries to reconstruct the target. The graph is the decoder's only input: no boxes, image tokens, confidence scores, or hidden parser states are passed through.

![GraphBind pipeline: image → frozen features → discrete graph → graph-only reconstruction](docs/images/graphbind-pipeline.svg)

## The idea

The graph stores object categories, binary attributes, and directed typed relations. Node IDs only connect edges to nodes; renaming or reordering nodes should not change the decoded result. This makes the graph inspectable and editable, while reconstruction provides a measurable test of what information survived the bottleneck.

```text
image → frozen vision encoder → graph parser → canonical graph
                                      ↑                ↓
                                      └── reconstruction loss ← graph decoder
```

The project treats reconstruction as a diagnostic, not proof that a graph is true. A model can reconstruct well using the wrong instance binding, a redundant node, or a spurious edge, so evaluation also needs matched controls and human checks.

## A research snapshot

One representation study fitted the same graph-ridge readout on 240 training photos and measured held-out explained variance on 48 matched photos. The terminal residual from vision-model block 30 was more recoverable from graph features than either the pooled native feature or the full native feature field.

![Held-out graph-ridge explained variance for three visual representations](docs/images/representation-fve.svg)

These are **linear recoverability diagnostics**, not end-to-end accuracy. They do not show that freely generated graphs have correct physical bindings or that graph-only reconstruction reliably beats matched controls. Natural-image grounding remains an open research problem; see the [research notes](docs/RESEARCH_NOTES.md).

## Repository map

- `graphbind/` — graph representations, encoders, parsers, decoders, and training utilities.
- `experiments/` — reproducible research entry points and analysis scripts; generated outputs and datasets are excluded.
- `configs/` — small experiment configurations.
- `tests/` — offline unit and regression tests.
- `docs/ARCHITECTURE.md` — model and mathematical contracts.
- `docs/RESEARCH_NOTES.md` — scope, current evidence, and limitations.

## Getting started

Python 3.11 or newer is required.

```bash
git clone https://github.com/diegobonilla98/graphbind.git
cd graphbind
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
```

Run the offline checks with:

```bash
python -m pytest -q
```

Experiments that use pretrained models or datasets require separate downloads and configuration. Those files are intentionally not stored in this repository. Do not expect the offline tests to reproduce the research figures; the linked documentation describes the study setup and limitations.

## License

Released under the [MIT License](LICENSE).
