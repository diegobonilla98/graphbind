# GraphBind research notes

GraphBind tests whether a canonical discrete scene graph can serve as a useful information bottleneck for visual representations. Its decoder accepts only graph symbols: object labels, binary attributes, and directed typed edges. Parser-side visual tokens, boxes, confidence values, and continuous instance states are not decoder inputs.

## What the current evidence says

A common graph-ridge probe on 240 training and 48 matched held photos found that the block-30 terminal residual was more recoverable from graph features (35.08% FVE) than pooled native features (24.95%) or the full native feature field (1.07%). This is a representation diagnostic: it measures linear recoverability under a shared protocol.

The finding does not establish that the graph parser emits correct relations or instance bindings. Separate natural-image tests still show grounding errors, and graph-only reconstruction has not established a reliable advantage for correct actor binding over matched controls. GraphBind therefore remains a research prototype; its natural-image grounding and reward claims are open.

## Evaluation principles

- Keep the graph as the decoder's sole input.
- Fit readouts and adapters using training data only.
- Compare against matched decoder-only, no-edge, and wrong-binding controls where applicable.
- Report raw metrics as well as metrics conditioned on graph validity.
- Separate exploratory development panels from independent confirmation data.
- Treat reconstruction as evidence about retained information, not semantic truth.

See [the architecture contract](ARCHITECTURE.md) for the model details and [the README](../README.md) for setup.
