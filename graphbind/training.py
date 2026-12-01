from dataclasses import asdict
from pathlib import Path
import json
import math
import random
import time
import torch
from torch.utils.data import DataLoader
from .checkpoint import read_checkpoint, restore_rng, write_checkpoint
from .config import TrainConfig
from .data import GraphCollator, GraphDataset, audit_vocabulary, read_examples, validate_split
from .discrete import GraphBatch
from .evaluation import evaluate_model
from .losses import complexity_penalty, counterfactual_margin, graph_consistency, graph_supervision, multipositive_infonce, reinforce_contrastive
from .model import GraphBind
from .schema import Vocabulary


def select_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def training_objective(model, batch, config, epoch: int, temperature: float):
    image = model.encode_image(model.inputs_to_device(batch["images"]), temperature)
    text = model.encode_text(model.inputs_to_device(batch["texts"]), temperature)
    contrastive = multipositive_infonce(image.embedding, text.embedding, batch["groups"], model.logit_scale)
    zero = image.embedding.sum() * 0
    supervision, regularization, consistency, oracle, counterfactual = zero, zero, zero, zero, zero
    negative = None
    if batch["negative_texts"] is not None:
        negative = model.encode_text(model.inputs_to_device(batch["negative_texts"]), temperature)
        owners = batch["negative_owners"].to(model.device)
        counterfactual = counterfactual_margin(image.embedding, text.embedding, negative.embedding, owners, config.margin)
    if model.config.mode != "plain":
        image_loss, _ = graph_supervision(image.prediction, batch["image_graphs"], model.vocabulary, True)
        text_loss, _ = graph_supervision(text.prediction, batch["text_graphs"], model.vocabulary, False)
        supervision = (image_loss + text_loss) / 2
        if negative is not None:
            negative_loss, _ = graph_supervision(negative.prediction, batch["negative_graphs"], model.vocabulary, False)
            supervision = (2 * supervision + negative_loss) / 3
        regularization = (complexity_penalty(image.prediction) + complexity_penalty(text.prediction)) / 2
        consistency = (graph_consistency(image.prediction, model.vocabulary) + graph_consistency(text.prediction, model.vocabulary)) / 2
    if model.config.mode == "strict":
        image_graph = GraphBatch.from_graphs(batch["image_graphs"], model.vocabulary, model.config.max_nodes, model.device)
        text_graph = GraphBatch.from_graphs(batch["text_graphs"], model.vocabulary, model.config.max_nodes, model.device)
        oracle_image, oracle_text = model.graph_encoder(image_graph), model.graph_encoder(text_graph)
        oracle = multipositive_infonce(oracle_image, oracle_text, batch["groups"], model.logit_scale)
        if negative is not None:
            negative_graph = GraphBatch.from_graphs(batch["negative_graphs"], model.vocabulary, model.config.max_nodes, model.device)
            oracle = oracle + config.counterfactual_weight * counterfactual_margin(oracle_image, oracle_text, model.graph_encoder(negative_graph), owners, config.margin)
    if model.config.mode == "strict":
        joint = min(1.0, max(0.0, (epoch - config.graph_warmup_epochs + 1) / max(1, config.joint_ramp_epochs)))
    else:
        joint = 1.0
    if config.discrete_estimator == "reinforce" and joint > 0 and model.config.mode == "strict":
        discrete_loss, policy_cost = reinforce_contrastive(image.prediction, text.prediction, model.graph_encoder, batch["groups"], model.logit_scale, config.policy_samples,
                                                         negative.prediction if negative is not None else None,
                                                         batch["negative_owners"].to(model.device), config.counterfactual_weight, config.margin)
    else:
        discrete_loss = contrastive + config.counterfactual_weight * counterfactual
        policy_cost = None
    total = joint * discrete_loss
    if model.config.mode != "plain":
        total = total + config.graph_weight * supervision + config.sparsity_weight * regularization + config.consistency_weight * consistency
    if model.config.mode == "strict":
        total = total + config.oracle_weight * oracle
    metrics = {"loss": float(total.detach()), "contrastive": float(contrastive.detach()), "graph_supervision": float(supervision.detach()), "counterfactual": float(counterfactual.detach()), "oracle_graph": float(oracle.detach()), "joint_weight": joint, "temperature": temperature}
    if policy_cost is not None:
        metrics["policy_sample_cost"] = policy_cost
    return total, metrics


def learning_rate_factor(step, total, warmup):
    if step < warmup:
        return (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(progress, 1)))


def train(config: TrainConfig):
    if config.discrete_estimator not in {"straight_through", "reinforce"}:
        raise ValueError("Unknown discrete gradient estimator")
    if config.discrete_estimator == "reinforce" and config.model.mode != "strict":
        raise ValueError("REINFORCE is only defined for strict graph mode")
    if config.num_workers != 0:
        raise ValueError("The model-bound processor collator currently requires num_workers=0")
    if config.batch_size < 2 or config.gradient_accumulation < 1:
        raise ValueError("batch_size >= 2 and gradient_accumulation >= 1 are required")
    output = Path(config.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(config.seed)
    random.seed(config.seed)
    device = select_device(config.device)
    examples, validation = read_examples(config.train_path), read_examples(config.val_path)
    if len(examples) < 2 or len(set(e.group_id for e in examples)) < 2:
        raise ValueError("Training requires at least two positive groups")
    validate_split(examples, validation, config.check_split_hashes)
    vocabulary = Vocabulary.load(config.vocabulary_path)
    audits = {"train": audit_vocabulary(examples, vocabulary, config.model.max_nodes), "val": audit_vocabulary(validation, vocabulary, config.model.max_nodes)}
    payload = None
    if config.resume_path:
        model, payload = read_checkpoint(config.resume_path, device)
        if model.vocabulary.fingerprint() != vocabulary.fingerprint():
            raise ValueError("Resume vocabulary differs")
        expected, actual = asdict(config.model), asdict(model.config)
        expected.pop("backbone_revision")
        actual.pop("backbone_revision")
        if expected != actual:
            raise ValueError("Model configuration differs from the resume checkpoint")
    else:
        model = GraphBind(config.model, vocabulary).to(device)
        model.initialize_semantics()
    config.save(output / "config.json")
    vocabulary.save(output / "vocabulary.json")
    metadata = {"torch": torch.__version__, "device": str(device), "data_audits": audits, "parameters": sum(p.numel() for p in model.parameters()), "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad), "status": "research_implementation_not_a_benchmark_claim"}
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    backbone_params, other_params = [], []
    for name, param in model.named_parameters():
        if param.requires_grad:
            (backbone_params if name.startswith("backbone.") else other_params).append(param)
    groups = [{"params": other_params, "lr": config.learning_rate}]
    if backbone_params:
        groups.append({"params": backbone_params, "lr": config.backbone_learning_rate if config.model.backbone != "tiny" else config.learning_rate})
    optimizer = torch.optim.AdamW(groups, weight_decay=config.weight_decay)
    base_lrs = [group["lr"] for group in groups]
    amp_enabled = config.amp and device.type == "cuda"
    amp_dtype = torch.bfloat16 if amp_enabled and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled and amp_dtype == torch.float16)
    collate = GraphCollator(model.backbone, config.max_negatives_per_example)
    validation_loader = DataLoader(GraphDataset(validation), batch_size=config.batch_size, collate_fn=collate, shuffle=False)
    batches_per_epoch = math.ceil(len(examples) / config.batch_size)
    updates_per_epoch = math.ceil(batches_per_epoch / config.gradient_accumulation)
    total_updates = updates_per_epoch * config.epochs
    warmup = int(total_updates * config.warmup_fraction)
    start_epoch, step, best_score = 0, 0, -1.0
    if payload is not None:
        optimizer.load_state_dict(payload["optimizer"])
        if payload["scaler"]:
            scaler.load_state_dict(payload["scaler"])
        start_epoch, step, best_score = payload["epoch"], payload["step"], payload["best_score"]
        restore_rng(payload)
    start = time.monotonic()
    for epoch in range(start_epoch, config.epochs):
        model.train()
        generator = torch.Generator().manual_seed(config.seed + epoch)
        loader = DataLoader(GraphDataset(examples), batch_size=config.batch_size, collate_fn=collate, shuffle=True, generator=generator)
        progress = max(0.0, (epoch - config.graph_warmup_epochs) / max(1, config.epochs - config.graph_warmup_epochs - 1))
        temperature = config.model.temperature_start * (config.model.temperature_end / config.model.temperature_start) ** progress
        optimizer.zero_grad(set_to_none=True)
        running = []
        for batch_index, batch in enumerate(loader):
            accumulation_start = batch_index // config.gradient_accumulation * config.gradient_accumulation
            accumulation_count = min(config.gradient_accumulation, len(loader) - accumulation_start)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                loss, metrics = training_objective(model, batch, config, epoch, temperature)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite objective at epoch {epoch}, batch {batch_index}")
            scaler.scale(loss / accumulation_count).backward()
            final_accumulation = (batch_index + 1) % config.gradient_accumulation == 0 or batch_index + 1 == len(loader)
            if final_accumulation:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.clip_grad_norm, error_if_nonfinite=True)
                factor = learning_rate_factor(step, total_updates, warmup)
                for group, base in zip(optimizer.param_groups, base_lrs):
                    group["lr"] = base * factor
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                step += 1
            running.append(metrics)
            if batch_index % config.log_every == 0:
                print(json.dumps({"epoch": epoch, "batch": batch_index, "step": step, **metrics}), flush=True)
        evaluation = evaluate_model(model, validation_loader, output / "val_graphs.jsonl")
        score = (evaluation["image_to_text_R@1"] + evaluation["text_to_image_R@1"]) / 2
        improved = score > best_score
        best_score = max(score, best_score)
        row = {"epoch": epoch, "step": step, "seconds": time.monotonic() - start, "train": {k: sum(m[k] for m in running) / len(running) for k in running[0]}, "validation": evaluation}
        with (output / "metrics.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
        write_checkpoint(output / "last.pt", model, config, optimizer, scaler, epoch + 1, step, best_score)
        if improved:
            write_checkpoint(output / "best.pt", model, config, optimizer, scaler, epoch + 1, step, best_score)
        print(json.dumps(row), flush=True)
    return model
