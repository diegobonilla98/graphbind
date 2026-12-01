from pathlib import Path
import json
import torch
from torch import Tensor
from .discrete import GraphBatch


def retrieval_metrics(image: Tensor, text: Tensor, groups: list[str], block_size: int = 256) -> dict:
    if image.shape != text.shape or len(image) != len(groups):
        raise ValueError("Evaluation expects aligned image/text vectors")
    n = len(image)
    if not n:
        raise ValueError("Empty retrieval evaluation")
    metrics = {}
    for name, first, second in [("image_to_text", image, text), ("text_to_image", text, image)]:
        ranks = []
        for start in range(0, n, block_size):
            scores = first[start:start + block_size].float() @ second.float().T
            positives = torch.tensor([[g == h for h in groups] for g in groups[start:start + block_size]], device=scores.device)
            best = scores.masked_fill(~positives, -torch.inf).max(-1).values
            rank = ((scores >= best[:, None] - 1e-7) & ~positives).sum(-1) + 1
            ranks.append(rank.cpu())
        ranks = torch.cat(ranks)
        for k in [1, 5, 10]:
            metrics[f"{name}_R@{k}"] = float((ranks <= min(k, n)).float().mean())
        metrics[f"{name}_median_rank"] = float(ranks.float().median())
    metrics["examples"] = n
    metrics["positive_groups"] = len(set(groups))
    metrics["tie_policy"] = "pessimistic_nonpositive_ties_rank_ahead"
    return metrics


def two_by_two_metrics(scores: Tensor, tolerance: float = 1e-7) -> dict:
    if scores.ndim != 3 or scores.shape[1:] != (2, 2):
        raise ValueError("Expected [examples, 2 images, 2 captions]")
    text_correct = (scores[:, 0, 0] > scores[:, 0, 1] + tolerance) & (scores[:, 1, 1] > scores[:, 1, 0] + tolerance)
    image_correct = (scores[:, 0, 0] > scores[:, 1, 0] + tolerance) & (scores[:, 1, 1] > scores[:, 0, 1] + tolerance)
    return {"text_accuracy": float(text_correct.float().mean()), "image_accuracy": float(image_correct.float().mean()), "group_accuracy": float((text_correct & image_correct).float().mean()), "examples": len(scores)}


@torch.no_grad()
def evaluate_model(model, loader, export_path: str | Path | None = None) -> dict:
    previous = model.training
    model.eval()
    images, texts, groups, margins, exports = [], [], [], [], []
    for batch in loader:
        image = model.encode_image(model.inputs_to_device(batch["images"]))
        text = model.encode_text(model.inputs_to_device(batch["texts"]))
        images.append(image.embedding.cpu())
        texts.append(text.embedding.cpu())
        groups.extend(batch["groups"])
        if batch["negative_texts"] is not None:
            negative = model.encode_text(model.inputs_to_device(batch["negative_texts"]))
            owners = batch["negative_owners"].to(model.device)
            positive_scores = (image.embedding[owners] * text.embedding[owners]).sum(-1)
            negative_scores = (image.embedding[owners] * negative.embedding).sum(-1)
            margins.extend((positive_scores - negative_scores).cpu().tolist())
        if export_path is not None and image.graph is not None:
            igraphs, tgraphs = image.graph.to_graphs(model.vocabulary), text.graph.to_graphs(model.vocabulary)
            for id_, ig, tg in zip(batch["ids"], igraphs, tgraphs):
                exports.append({"id": id_, "image_graph": ig.model_dump(), "text_graph": tg.model_dump()})
    metrics = retrieval_metrics(torch.cat(images), torch.cat(texts), groups)
    if margins:
        values = torch.tensor(margins)
        metrics.update({"counterfactual_accuracy": float((values > 1e-7).float().mean()), "counterfactual_tie_fraction": float((values.abs() <= 1e-7).float().mean()), "counterfactual_mean_margin": float(values.mean()), "counterfactual_pairs": len(values)})
    if export_path is not None:
        Path(export_path).write_text("".join(json.dumps(row) + "\n" for row in exports), encoding="utf-8")
    model.train(previous)
    return metrics


@torch.no_grad()
def bottleneck_audit(model, graph: GraphBatch, original_embedding: Tensor | None = None) -> dict:
    if model.config.mode != "strict":
        raise ValueError("Bottleneck audits apply only to strict mode")
    previous = model.training
    model.eval()
    graph.validate_discrete()
    embedding = model.graph_encoder(graph)
    exported = graph.to_graphs(model.vocabulary)
    restored = GraphBatch.from_graphs(exported, model.vocabulary, model.config.max_nodes, model.device)
    rebuilt = model.graph_encoder(restored)
    order = torch.randperm(model.config.max_nodes, device=model.device)
    permuted = model.graph_encoder(graph.permute(order))
    metrics = {"json_roundtrip_max_abs_error": float((embedding - rebuilt).abs().max()), "permutation_max_abs_error": float((embedding - permuted).abs().max()), "discrete_forward": True}
    if original_embedding is not None:
        metrics["end_to_end_roundtrip_max_abs_error"] = float((original_embedding - rebuilt).abs().max())
    model.train(previous)
    return metrics
