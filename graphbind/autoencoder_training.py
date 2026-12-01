from __future__ import annotations
from dataclasses import asdict, dataclass, field
from pathlib import Path
import hashlib
import json
import random
import time
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from .autoencoder import ImageGraphAutoencoder, autoencoder_objective
from .checkpoint import restore_rng
from .config import ModelConfig
from .discrete import GraphBatch
from .evaluation import retrieval_metrics
from .features import FeatureDataset, collate_features
from .image_data import atomic_json, image_sha256, validate_image_graph, validate_image_splits
from .schema import Vocabulary
from .order_policy import ORDER_POLICY_VERSION
from .training import learning_rate_factor, select_device


@dataclass
class AutoencoderTrainConfig:
    train_path: str = "data/image_autoencoder/features/train.jsonl"
    val_path: str = "data/image_autoencoder/features/val.jsonl"
    joint_train_path: str | None = None
    vocabulary_path: str = "configs/image_ontology.json"
    output_dir: str = "runs/image_autoencoder"
    input_kind: str = "pooled"
    normalize_targets: bool = True
    device: str = "auto"
    seed: int = 17
    batch_size: int = 32
    decoder_epochs: int = 3
    parser_epochs: int = 5
    joint_epochs: int = 12
    learning_rate: float = 0.0002
    weight_decay: float = 0.01
    graph_weight: float = 1.0
    joint_graph_weight: float = 0.0
    kl_weight: float = 0.01
    estimator: str = "reinforce"
    policy_samples: int = 4
    amp: bool = True
    log_every: int = 20
    resume_path: str | None = None
    initialize_from_checkpoint: str | None = None
    max_epochs_this_run: int | None = None
    require_reviewed_validation: bool = False
    model: ModelConfig = field(default_factory=lambda: ModelConfig(max_nodes=32, semantic_initialization=False))

    def __post_init__(self):
        if self.input_kind not in {"pooled", "tokens"} or self.model.mode != "strict":
            raise ValueError("Autoencoder requires strict mode and pooled/tokens input_kind")
        if self.estimator not in {"reinforce", "straight_through"}:
            raise ValueError("Invalid autoencoder discrete estimator")
        if self.policy_samples < 2 or self.decoder_epochs < 0 or self.parser_epochs < 1 or self.joint_epochs < 0:
            raise ValueError("Parser warm-start requires >=1 epoch; decoder/joint epochs must be >=0; policy_samples must be >=2")
        if self.resume_path and self.initialize_from_checkpoint:
            raise ValueError("Choose epoch-boundary resume or a new curriculum stage initialized from a checkpoint")
        if self.batch_size < 1 or self.learning_rate <= 0 or self.log_every < 1:
            raise ValueError("Invalid batch size, learning rate, or logging interval")
        if min(self.graph_weight, self.joint_graph_weight, self.kl_weight) < 0:
            raise ValueError("Autoencoder objective weights must be nonnegative")
        if self.max_epochs_this_run is not None and self.max_epochs_this_run < 1:
            raise ValueError("max_epochs_this_run must be positive when set")
        if self.model.dropout != 0:
            raise ValueError("Use dropout=0 for the deterministic fixed-reference parser")
        if self.model.semantic_initialization:
            raise ValueError("Cached-feature autoencoders use supervised initialization; set semantic_initialization=false")

    @property
    def epochs(self):
        return self.decoder_epochs + self.parser_epochs + self.joint_epochs

    def phase(self, epoch: int):
        if epoch < self.decoder_epochs:
            return "decoder"
        return "parser" if epoch < self.decoder_epochs + self.parser_epochs else "joint"

    @classmethod
    def load(cls, path: str | Path):
        value = json.loads(Path(path).read_text())
        value["model"] = ModelConfig(**value.get("model", {}))
        return cls(**value)


def training_signature(config: AutoencoderTrainConfig, train: FeatureDataset, val: FeatureDataset, vocabulary: Vocabulary, joint: FeatureDataset) -> str:
    settings = asdict(config)
    for name in ["output_dir", "resume_path", "max_epochs_this_run", "device", "log_every"]:
        settings.pop(name)
    if not config.initialize_from_checkpoint:
        settings.pop('initialize_from_checkpoint')
    payload = {"settings": settings, "train": train.records, "val": val.records, "joint": joint.records,
               "vocabulary": vocabulary.fingerprint()}
    if config.initialize_from_checkpoint:
        payload["initial_checkpoint_sha256"] = image_sha256(config.initialize_from_checkpoint)
    if config.model.parser_kind == 'spatial_order':
        payload['spatial_order_policy'] = ORDER_POLICY_VERSION
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def initialize_curriculum_stage(model: ImageGraphAutoencoder, path: str | Path, feature_identity: dict):
    prior, payload = load_autoencoder(path, model.device)
    if asdict(prior.config) != asdict(model.config) or prior.feature_dim != model.feature_dim:
        raise ValueError('Curriculum checkpoint architecture differs; do not silently change graph capacity')
    if prior.vocabulary.fingerprint() != model.vocabulary.fingerprint():
        raise ValueError('Curriculum vocabulary differs; an explicit ontology migration is required')
    if payload['feature_identity'] != feature_identity:
        raise ValueError('Curriculum checkpoint uses a different frozen feature identity')
    model.load_state_dict(prior.state_dict(), strict=True)


def save_autoencoder(path: str | Path, model, config, optimizer, epoch, step, best, mean, variance, signature, feature_identity, cache_signature):
    path = Path(path)
    payload = {"format": "image_graph_autoencoder_v1", "model": model.state_dict(),
               "config": asdict(config), "feature_dim": model.feature_dim,
               "vocabulary": model.vocabulary.as_dict(), "vocabulary_hash": model.vocabulary.fingerprint(),
               "optimizer": optimizer.state_dict(), "epoch": epoch, "step": step, "best_fve": best,
               "target_mean": mean.cpu(), "target_variance": variance.cpu(), "training_signature": signature,
               "feature_identity": feature_identity, "cache_signature": cache_signature,
               "torch_rng": torch.get_rng_state(), "python_rng": random.getstate(),
               "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}
    if model.config.parser_kind == 'spatial_order':
        payload['spatial_order_policy'] = ORDER_POLICY_VERSION
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_autoencoder(path: str | Path, device="cpu"):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("format") != "image_graph_autoencoder_v1":
        raise ValueError("Expected an image-graph autoencoder checkpoint")
    data = payload["vocabulary"]
    vocabulary = Vocabulary(**{k: tuple(tuple(x) if isinstance(x, list) else x for x in v) for k, v in data.items()})
    if vocabulary.fingerprint() != payload["vocabulary_hash"]:
        raise ValueError("Autoencoder vocabulary checksum mismatch")
    config = ModelConfig(**payload["config"]["model"])
    model = ImageGraphAutoencoder(config, vocabulary, payload["feature_dim"]).to(device)
    model.load_state_dict(payload["model"], strict=True)
    return model, payload


@torch.inference_mode()
def evaluate_autoencoder(model, loader, training_mean: torch.Tensor, export_path: Path | None = None) -> dict:
    previous = model.training
    model.eval()
    targets, predictions, oracles, groups, exports = [], [], [], [], []
    symbols, node_counts, edge_counts = [], [], []
    supervision_sum = 0.0
    roundtrip, permutation = 0.0, 0.0
    for batch in loader:
        target = batch["target"].to(model.device)
        result = model(batch["tokens"].to(model.device), batch["padding"].to(model.device))
        graphs = result.graph.to_graphs(model.vocabulary)
        restored = GraphBatch.from_graphs(graphs, model.vocabulary, model.config.max_nodes, model.device)
        rebuilt = model.decode_graph(restored)
        order = torch.arange(model.config.max_nodes - 1, -1, -1, device=model.device)
        permuted = model.decode_graph(result.graph.permute(order))
        roundtrip = max(roundtrip, float((result.features - rebuilt).abs().max()))
        permutation = max(permutation, float((result.features - permuted).abs().max()))
        oracle_graphs = GraphBatch.from_graphs([e.graph for e in batch["examples"]], model.vocabulary, model.config.max_nodes, model.device)
        targets.append(target.cpu())
        predictions.append(result.features.cpu())
        oracles.append(model.decode_graph(oracle_graphs).cpu())
        loss, _ = autoencoder_objective(model, batch, "parser", target.new_tensor(1.0))
        supervision_sum += float(loss) * len(target)
        for example, graph in zip(batch["examples"], graphs):
            groups.append(example.provenance.get("image_sha256", example.id))
            symbols.append(graph.model_dump_json())
            node_counts.append(len(graph.nodes))
            edge_counts.append(len(graph.edges))
            exports.append({"id": example.id, "image_path": example.image_path,
                            "review_status": example.review_status, "graph": graph.model_dump()})
    target, predicted, oracle = torch.cat(targets), torch.cat(predictions), torch.cat(oracles)
    baseline_error = (target - training_mean.cpu()).square().sum()
    if baseline_error <= 1e-12:
        raise ValueError("Evaluation targets have no variation relative to the training mean")
    metrics = {"fve": float(1 - (target - predicted).square().sum() / baseline_error),
               "oracle_fve": float(1 - (target - oracle).square().sum() / baseline_error),
               "mse": float((target - predicted).square().mean()),
               "cosine": float(F.cosine_similarity(target, predicted).mean()),
               "graph_supervision": supervision_sum / len(target),
               "unique_serialized_graph_fraction": len(set(symbols)) / len(symbols),
               "mean_predicted_nodes": sum(node_counts) / len(node_counts),
               "mean_predicted_edges": sum(edge_counts) / len(edge_counts),
               "json_roundtrip_max_abs_error": roundtrip, "permutation_max_abs_error": permutation,
               "human_approved_examples": sum(e.review_status == "approved" for e in loader.dataset.examples)}
    if len(set(groups)) > 1:
        metrics.update(retrieval_metrics(F.normalize(predicted, dim=-1), F.normalize(target, dim=-1), groups))
    else:
        metrics.update(retrieval_available=False, examples=len(target), positive_groups=len(set(groups)))
    if export_path:
        export_path.write_text("".join(json.dumps(e) + "\n" for e in exports), encoding="utf-8")
    model.train(previous)
    return metrics


def train_autoencoder(config: AutoencoderTrainConfig):
    output = Path(config.output_dir)
    if (output / "last.pt").exists() and not config.resume_path:
        raise FileExistsError("Run already has checkpoints; select a fresh output_dir or resume explicitly")
    output.mkdir(parents=True, exist_ok=True)
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    torch.set_float32_matmul_precision("high")
    device = select_device(config.device)
    train = FeatureDataset(config.train_path, config.input_kind, config.normalize_targets)
    val = FeatureDataset(config.val_path, config.input_kind, config.normalize_targets)
    joint = FeatureDataset(config.joint_train_path, config.input_kind, config.normalize_targets) if config.joint_train_path else train
    if train.signature != val.signature or train.signature != joint.signature:
        raise ValueError("Train/validation features use different frozen backbones or preprocessing")
    for dataset in [train, val, joint] if joint is not train else [train, val]:
        for record, example in zip(dataset.records, dataset.examples):
            if record["image_sha256"] != image_sha256(example.image_path):
                raise ValueError("Source image changed after frozen features were cached")
    if any(e.split != "train" for e in train.examples + joint.examples) or any(e.split != "val" for e in val.examples):
        raise ValueError("Feature manifest splits do not match the training/validation roles")
    validate_image_splits(train.examples + val.examples + joint.examples)
    if any(e.review_status == "rejected" for e in train.examples + val.examples + joint.examples):
        raise ValueError("Rejected annotations must not be used for training or validation")
    if config.require_reviewed_validation and any(e.review_status != "approved" for e in val.examples):
        raise ValueError("Human-reviewed validation was requested; approve the annotations before training")
    vocabulary = Vocabulary.load(config.vocabulary_path)
    for row in train.examples + val.examples:
        validate_image_graph(row.graph, vocabulary, config.model.max_nodes)
    if config.joint_graph_weight > 0:
        for row in joint.examples:
            validate_image_graph(row.graph, vocabulary, config.model.max_nodes)
    signature = training_signature(config, train, val, vocabulary, joint)
    loader = DataLoader(joint, batch_size=config.batch_size, collate_fn=collate_features, shuffle=False)
    targets = torch.cat([batch["target"] for batch in loader])
    mean = targets.mean(0)
    variance = (targets - mean).square().mean()
    if variance < 1e-12:
        raise ValueError("Frozen training features are constant; autoencoder training would be uninformative")
    model = ImageGraphAutoencoder(config.model, vocabulary, targets.shape[-1]).to(device)
    if config.initialize_from_checkpoint:
        initialize_curriculum_stage(model, config.initialize_from_checkpoint, train.identity)
    with torch.no_grad():
        if not config.initialize_from_checkpoint:
            model.reconstructor.weight.zero_()
            model.reconstructor.bias.copy_(mean)
    start_epoch, step, best = 0, 0, -float("inf")
    payload = None
    if config.resume_path:
        model, payload = load_autoencoder(config.resume_path, device)
        if payload["training_signature"] != signature:
            raise ValueError("Resume configuration, ontology, or feature data differs")
        start_epoch, step, best = payload["epoch"], payload["step"], payload["best_fve"]
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=config.learning_rate,
                                 weight_decay=config.weight_decay, fused=device.type == "cuda")
    if payload:
        optimizer.load_state_dict(payload["optimizer"])
        restore_rng(payload)
    atomic_json(output / "config.json", asdict(config))
    vocabulary.save(output / "vocabulary.json")
    atomic_json(output / "metadata.json", {"cache_signature": train.signature, "training_signature": signature,
                "torch": str(torch.__version__), "feature_dim": model.feature_dim,
                "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                "evaluation_scope": "unreviewed_annotations" if any(e.review_status != "approved" for e in val.examples) else "human_approved_annotations"})
    warmup_steps = ((len(train) + config.batch_size - 1) // config.batch_size) * (config.decoder_epochs + config.parser_epochs)
    total_steps = warmup_steps + len(loader) * config.joint_epochs
    end_epoch = config.epochs if config.max_epochs_this_run is None else min(config.epochs, start_epoch + config.max_epochs_this_run)
    validation_loader = DataLoader(val, batch_size=config.batch_size, collate_fn=collate_features)
    atomic_json(output / "state.json", {"status": "running", "epoch": start_epoch, "step": step})
    started = time.monotonic()
    try:
        for epoch in range(start_epoch, end_epoch):
            model.train()
            phase = config.phase(epoch)
            if epoch == config.decoder_epochs + config.parser_epochs:
                model.anchor_parser()
            generator = torch.Generator().manual_seed(config.seed + epoch)
            epoch_data = joint if phase == "joint" else train
            loader = DataLoader(epoch_data, batch_size=config.batch_size, collate_fn=collate_features, shuffle=True, generator=generator)
            logs = []
            temperature = config.model.temperature_start * (config.model.temperature_end / config.model.temperature_start) ** (epoch / max(1, config.epochs - 1))
            if device.type == "cuda":
                torch.cuda.synchronize()
            epoch_start = time.monotonic()
            for i, batch in enumerate(loader):
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=config.amp and device.type == "cuda"):
                    loss, metrics = autoencoder_objective(model, batch, phase, variance, config.estimator,
                        config.policy_samples, config.joint_graph_weight if phase == "joint" else config.graph_weight, config.kl_weight, temperature)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite autoencoder loss at epoch={epoch}, batch={i}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                factor = learning_rate_factor(step, total_steps, int(total_steps * 0.05))
                for group in optimizer.param_groups:
                    group["lr"] = config.learning_rate * factor
                optimizer.step()
                step += 1
                logs.append(metrics)
                if i % config.log_every == 0:
                    print(json.dumps({"epoch": epoch, "phase": phase, "step": step, **metrics}), flush=True)
            if device.type == "cuda":
                torch.cuda.synchronize()
            epoch_seconds = time.monotonic() - epoch_start
            validation = evaluate_autoencoder(model, validation_loader, mean, output / "val_graphs.jsonl")
            selection_metric = 'negative_graph_supervision' if config.decoder_epochs == 0 and config.joint_epochs == 0 else 'fve'
            selection_score = -validation['graph_supervision'] if selection_metric == 'negative_graph_supervision' else validation['fve']
            improved = selection_score > best
            best = max(best, selection_score)
            row = {"epoch": epoch, "phase": phase, "step": step, "seconds": time.monotonic() - started,
                   "selection_metric": selection_metric, "selection_score": selection_score,
                   "train_samples_per_second": len(epoch_data) / epoch_seconds,
                   "train": {k: sum(r[k] for r in logs) / len(logs) for k in logs[0]}, "validation": validation}
            with (output / "metrics.jsonl").open("a") as handle:
                handle.write(json.dumps(row) + "\n")
            save_autoencoder(output / "last.pt", model, config, optimizer, epoch + 1, step, best, mean, variance, signature, train.identity, train.signature)
            if improved:
                save_autoencoder(output / "best.pt", model, config, optimizer, epoch + 1, step, best, mean, variance, signature, train.identity, train.signature)
            atomic_json(output / "state.json", {"status": "completed" if epoch + 1 == config.epochs else "checkpointed", "epoch": epoch + 1, "step": step})
            print(json.dumps(row), flush=True)
    except BaseException as error:
        atomic_json(output / "state.json", {"status": "failed", "epoch": epoch, "step": step, "error_type": type(error).__name__})
        raise
    return model
