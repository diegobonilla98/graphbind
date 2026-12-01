from dataclasses import asdict, dataclass, field
from pathlib import Path
import json


@dataclass
class ModelConfig:
    backbone: str = "siglip2"
    backbone_id: str = "google/siglip2-so400m-patch16-384"
    backbone_revision: str | None = None
    backbone_tuning: str = "frozen"
    lora_rank: int = 16
    lora_alpha: float = 32.0
    mode: str = "strict"
    max_nodes: int = 24
    dim: int = 256
    heads: int = 8
    parser_layers: int = 3
    graph_layers: int = 3
    output_dim: int = 512
    dropout: float = 0.0
    temperature_start: float = 1.0
    temperature_end: float = 0.3
    stochastic_bottleneck: bool = False
    tiny_image_size: int = 64
    tiny_patch_size: int = 8
    tiny_vocab_size: int = 2048
    tiny_text_length: int = 32
    semantic_initialization: bool = True
    parser_kind: str = 'slots'
    spatial_order_scale: float = 20.

    def __post_init__(self):
        if self.parser_kind not in {'slots', 'spatial_anchors', 'spatial_presence', 'spatial_order'}:
            raise ValueError('Unknown parser kind')
        if not 0 < self.spatial_order_scale < 1000:
            raise ValueError('Spatial order scale must be positive and below 1000')
        if self.parser_kind == 'spatial_order' and self.stochastic_bottleneck:
            raise ValueError('Use correlated REINFORCE for stochastic spatial order; stochastic straight-through decoding is unsupported')
        if self.parser_kind != 'slots' and self.dim % 4:
            raise ValueError('Spatial parser dimension must be divisible by four')
        if self.mode not in {"strict", "auxiliary", "plain"}:
            raise ValueError("mode must be strict, auxiliary, or plain")
        if self.backbone_tuning not in {"frozen", "lora", "full"}:
            raise ValueError("Invalid backbone_tuning")
        if self.dim % self.heads or self.max_nodes < 1:
            raise ValueError("dim must be divisible by heads and max_nodes must be positive")
        if min(self.temperature_start, self.temperature_end) <= 0:
            raise ValueError("Bottleneck temperatures must be positive")


@dataclass
class TrainConfig:
    train_path: str = "data/train.jsonl"
    val_path: str = "data/val.jsonl"
    vocabulary_path: str = "data/vocabulary.json"
    output_dir: str = "runs/graphbind"
    device: str = "auto"
    seed: int = 17
    batch_size: int = 8
    max_negatives_per_example: int = 2
    epochs: int = 20
    graph_warmup_epochs: int = 3
    joint_ramp_epochs: int = 3
    learning_rate: float = 2e-4
    backbone_learning_rate: float = 1e-5
    weight_decay: float = 0.01
    warmup_fraction: float = 0.05
    gradient_accumulation: int = 1
    clip_grad_norm: float = 1.0
    num_workers: int = 0
    amp: bool = True
    graph_weight: float = 1.0
    counterfactual_weight: float = 1.0
    oracle_weight: float = 0.3
    sparsity_weight: float = 0.001
    consistency_weight: float = 0.02
    margin: float = 0.15
    discrete_estimator: str = "straight_through"
    policy_samples: int = 4
    log_every: int = 20
    resume_path: str | None = None
    check_split_hashes: bool = True
    model: ModelConfig = field(default_factory=ModelConfig)

    def save(self, path: str | Path):
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        data["model"] = ModelConfig(**data.get("model", {}))
        return cls(**data)
