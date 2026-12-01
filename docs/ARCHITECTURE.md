# Architecture and mathematical contract

## 1. Representation

For each input, the parser predicts up to K object slots, C object categories, A binary attributes per slot, and R binary predicates for each ordered pair. Category zero is the null/padding symbol. Multiple predicates may hold simultaneously. Self-edges are disallowed in this implementation.

The bottleneck is:

    G = (one_hot_object_labels, binary_attributes, binary_directed_relations)

It is not a tensor of continuous instance features. Normalized bounding boxes are auxiliary parser outputs used for grounding, matching, and relation proposal. They are deliberately absent from G. Prediction confidence, logit magnitudes, and slot identity are also absent.

A graph can be exported, inspected, edited, imported, and embedded without the original image or sentence. Node IDs are only references for attaching edges and do not receive embeddings.

## 2. Encoders and graph parsers

SigLIP2 supplies dense image tokens and contextual text tokens. The two modalities have separate projection layers and Transformer set-query decoders. Each decoder predicts object classes, attributes, boxes, and directed relation logits.

A relation candidate combines separate subject and object projections, their elementwise interaction, their difference, and image-only relative geometry. This makes direction representable. It does not guarantee that training will learn the correct direction.

The semantic initializer obtains fixed label vectors from the pretrained text tower, projects them reproducibly into the graph dimension, and initializes graph label embeddings and parser class heads. These weights remain trainable. This is semantic initialization, not a proof of open-vocabulary inference. Vocabulary indices and shapes are immutable within a checkpoint.

## 3. Strict forward pass and gradient estimators

For an object distribution, the default forward value is an exact one-hot argmax. Attribute and edge values are exact binary threshold decisions. A custom autograd operation returns the hard tensor directly, avoiding floating-point residuals from a naive `hard + soft - soft.detach()` expression.

The backward pass uses the derivative of a softmax or sigmoid surrogate with an annealed temperature. Optional Gumbel/logistic noise makes the forward sample stochastic. This is a straight-through estimator and is biased.

The alternative estimator samples genuine categorical and Bernoulli graph decisions. It sums log probabilities only for decisions that survive the conditional graph factorization: object labels for every slot, attributes for active nodes, and relations between distinct active nodes. Inactive attributes and edges are marginalized out rather than charged arbitrary sampled log probabilities.

For sample s, let L_s be the full batch contrastive cost and log p_s the joint log probability of both modality graphs, including sampled negative-caption graphs when present. The implemented policy term is:

    mean_s [(L_s - mean_{t != s} L_t).detach() * log p_s]

The graph encoder also receives ordinary gradients from `mean_s L_s`. The baseline uses independent samples and is detached. Summing the entire batch log probability is important: InfoNCE couples all examples through the denominator. Replacing it with a superficially local per-example reward would generally omit dependencies. Variance can still be substantial.

## 4. Directed graph transformer

The shared graph encoder contains:

* Discrete-label lookup embeddings and a count-aware attribute sum.
* Incoming and outgoing degree features and short random-walk return probabilities, computed from the discrete adjacency.
* Separate incoming and outgoing edge-conditioned message functions.
* Global self-attention with distinct forward-edge and reverse-edge biases.
* Directed edge updates using ordered endpoint features.
* A distinguished global graph readout token, but no node-index positional embeddings.
* A final role-sensitive multiplicative subject-relation-object binding pool and explicit node/edge counts.

The graph-level vector is L2-normalized. All per-node operations are shared; neighborhood aggregation is permutation invariant; edge indices are permuted alongside nodes. Consequently, graph-level output is invariant to node renumbering, up to numerical roundoff.

This combines local message passing and global attention in the spirit of GraphGPS. It is a custom small-graph model, not an exact GraphGPS reproduction. Dense attention and relation tensors cost at least O(K^2), with relation logits O(K^2 R). It is not a linear-time graph transformer or a universal graph-isomorphism solver. Random-walk features and multiplicative binding do not remove all graph expressivity limits.

## 5. Supervision and matching

A Hungarian assignment matches predicted slots to annotated nodes using category, known attributes, and optional box costs. Two subsequent approximate relational refinements include relation consistency with the current assignment. This is not an exact solver for quadratic graph matching and is especially worth auditing when multiple objects share identical labels and attributes.

The object loss handles unmatched slots as null only for complete node annotations. Attribute and relation BCE use explicit observation masks. Missing facts are not false facts. An uncertain edge remains unobserved even when a graph otherwise claims complete edge annotation.

Positive labels are moderately upweighted. Grounding uses L1 and generalized-IoU-style losses. Inverse and symmetric relations are regularized only when declared in the vocabulary. Acyclicity is optional for specifically declared predicates such as `part of`; arbitrary scene graphs are not forced to be DAGs.

## 6. Objective and curriculum

The main training objective combines:

    joint_weight * (multi_positive_InfoNCE + counterfactual_margin)
    + graph_weight * masked_graph_supervision
    + oracle_weight * teacher_graph_contrastive_training
    + small complexity and declared-consistency penalties

The teacher-graph objective trains the graph encoder using annotations. It is not a route through which the deployed model can bypass its own predicted graph.

Image and caption graphs are not forced to be identical. Captions can describe only part of an image. Their vectors are aligned through retrieval objectives, rather than through a direct equality loss between their node sets. A dedicated learned partial-graph matching reranker is not implemented.

Warmup matters. If both parsers initially produce essentially the same graph for every input, contrastive learning has little useful structure to exploit. The included diagnostic shows that a short fixed warmup can fail, while a longer supervised warmup permits the tiny model to learn reversed roles. Real-data warmup should be selected using independent graph and binding validation, not copied blindly from the diagnostic.

## 7. What the bottleneck proves and does not prove

Mechanical round-trip and permutation tests establish that the final vector factors through the exported graph, not through hidden continuous features or node order. They do not establish that every emitted graph fact is true.

A discrete graph can still carry spurious information through hallucinated labels, redundant nodes, unnecessary edges, or arbitrary ontology choices. Supervised anchors, limited vocabularies, complexity control, counterfactual interventions, and human audits reduce this risk without mathematically eliminating it.

This implementation does not fully represent negation scope, quantifiers, unrestricted text, typography, photometric detail, or arbitrary multi-role events. Such information cannot be recovered after it has been discarded. A richer graph schema is a separate experimental variable and must not be confused with a continuous bypass.
