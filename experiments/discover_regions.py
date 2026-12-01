from pathlib import Path
import json
import statistics
import time
import torch
from graphbind.discovery import MergeConfig, RegionDiscovery
from graphbind.image_data import atomic_json
from graphbind.pfrpn_discovery import PFRPNDiscovery
from graphbind.yoloe_discovery import YOLOEDiscovery


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/discovery.json"


def run_discovery(config_path: str | Path = CONFIG):
    settings = json.loads(Path(config_path).read_text())
    device = settings["device"]
    if not torch.cuda.is_available():
        raise RuntimeError("The dual-model GPU discovery experiment requires CUDA")
    output = Path(settings["output_dir"])
    output = output if output.is_absolute() else ROOT / output
    if (output / "benchmark.json").exists():
        raise FileExistsError("Benchmark exists; use a fresh output_dir to preserve its measurements")
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(settings["cpu_threads"])
    torch.set_float32_matmul_precision("high")
    started = time.perf_counter()
    yolo = YOLOEDiscovery(**settings["yoloe"], device=device, half=settings["half"])
    pfrpn = PFRPNDiscovery(**settings["pfrpn"], device=device, half=settings["half"])
    torch.cuda.synchronize()
    loading_seconds = time.perf_counter() - started
    modes = {}
    for parallel in settings["parallel_modes"]:
        discovery = RegionDiscovery(yolo, pfrpn, MergeConfig(**settings["merge"]), parallel=parallel)
        try:
            warmup_started = time.perf_counter()
            for _ in range(settings["warmup_rounds"]):
                for path in settings["images"]:
                    discovery.discover(path)
            torch.cuda.synchronize()
            warmup_seconds = time.perf_counter() - warmup_started
            timings, rows = [], []
            for repeat in range(settings["measured_rounds"]):
                for path in settings["images"]:
                    torch.cuda.synchronize()
                    started = time.perf_counter()
                    row = discovery.discover(path)
                    torch.cuda.synchronize()
                    timings.append(time.perf_counter() - started)
                    if repeat == 0:
                        rows.append(row)
            name = "parallel" if parallel else "sequential"
            mode_dir = output / name
            mode_dir.mkdir(exist_ok=True)
            for row in rows:
                atomic_json(mode_dir / f"{Path(row['image_path']).stem}.json", row)
            ordered = sorted(timings)
            modes[name] = {"samples": len(timings), "median_seconds": statistics.median(timings),
                "warmup_seconds": warmup_seconds, "sample_seconds": timings,
                "p95_seconds": ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))],
                "mean_seconds": statistics.mean(timings), "images_per_second": len(timings) / sum(timings),
                "per_image_counts": {Path(row["image_path"]).stem: row["counts"] for row in rows}}
        finally:
            discovery.close()
    report = {"settings": settings, "loading_seconds": loading_seconds, "modes": modes,
              "torch": str(torch.__version__), "gpu": torch.cuda.get_device_name(),
              "scope": "Real checkpoint discovery, image decoding and merge included; model loading and warmup reported separately; no labeling API calls or training."}
    atomic_json(output / "benchmark.json", report)
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    run_discovery()
