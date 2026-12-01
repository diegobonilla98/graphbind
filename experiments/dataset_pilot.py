from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import hashlib
import json
import random
import time
import traceback
import torch
from graphbind.annotation_client import RequestLedger, StructuredImageTeacher, TeacherModel
from graphbind.discovery import MergeConfig, RegionDiscovery
from graphbind.graph_completion import CompletedGraph, validate_coverage
from graphbind.graph_review import review_animal_age_claims, review_graph
from graphbind.image_data import atomic_json, image_sha256
from graphbind.region_completion import complete_regions
from graphbind.discovery import DiscoveredRegion


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/dataset_pilot.json"


def select_samples(settings: dict, output: Path) -> list[dict]:
    sample_path = output / "samples.json"
    identity = {k: settings[k] for k in ["image_dir", "sample_size", "seed", "exclude_ids"]}
    if sample_path.exists():
        saved = json.loads(sample_path.read_text())
        if saved["selection"] != identity:
            raise ValueError("Existing sample selection differs; use a fresh output_dir")
        rows = saved["images"]
        for row in rows:
            if image_sha256(row["image_path"]) != row["image_sha256"]:
                raise ValueError("Sample image changed since selection")
        return rows
    candidates = sorted(p for p in Path(settings["image_dir"]).glob("*.jpg") if p.stem not in settings["exclude_ids"])
    random.Random(settings["seed"]).shuffle(candidates)
    rows, seen = [], set()
    for path in candidates:
        digest = image_sha256(path)
        if digest in seen:
            continue
        seen.add(digest)
        rows.append({"id": path.stem, "image_path": str(path.resolve()), "image_sha256": digest,
            "source_group": "image-sha256:" + digest, "usage": "development_only"})
        if len(rows) == settings["sample_size"]:
            break
    if len(rows) != settings["sample_size"]:
        raise ValueError("Insufficient distinct images for requested sample")
    atomic_json(sample_path, {"selection": identity, "images": rows})
    return rows


def discover_samples(settings: dict, rows: list[dict], output: Path) -> None:
    config = json.loads((ROOT / settings["discovery_config"]).read_text())
    identity={k:config[k] for k in ['half','merge','yoloe','pfrpn']}
    identity['checkpoint_hashes']={}
    for key in ['yoloe','pfrpn']:
        with Path(config[key]['checkpoint']).open('rb') as handle:
            identity['checkpoint_hashes'][key]=hashlib.file_digest(handle,'sha256').hexdigest()
    identity_path=output/'discovery_identity.json'
    if identity_path.exists() and json.loads(identity_path.read_text())!=identity:
        raise ValueError('Discovery settings or checkpoint content changed; choose a fresh output directory')
    atomic_json(identity_path,identity)
    pending = [r for r in rows if not (output / "discovery" / f"{r['id']}.json").exists()]
    if not pending:
        return
    from graphbind.pfrpn_discovery import PFRPNDiscovery
    from graphbind.yoloe_discovery import YOLOEDiscovery
    torch.set_num_threads(config["cpu_threads"])
    torch.set_float32_matmul_precision("high")
    yolo = YOLOEDiscovery(**config["yoloe"], device=config["device"], half=config["half"])
    pf = PFRPNDiscovery(**config["pfrpn"], device=config["device"], half=config["half"])
    pipeline = RegionDiscovery(yolo, pf, MergeConfig(**config["merge"]), parallel=False)
    try:
        for row in pending:
            result = pipeline.discover(row["image_path"])
            atomic_json(output / "discovery" / f"{row['id']}.json", result)
            print(json.dumps({"stage": "discovery", "id": row["id"], "counts": result["counts"]}), flush=True)
    finally:
        pipeline.close()


def run_pilot(config_path: Path = CONFIG) -> dict:
    settings = json.loads(config_path.read_text())
    output = ROOT / settings["output_dir"]
    output.mkdir(parents=True, exist_ok=True)
    rows = select_samples(settings, output)
    annotation_identity={k:settings[k] for k in ['teacher','crop_reasoning_effort','batch_size','max_output_tokens']}
    annotation_identity['compact_context']=settings.get('compact_context',False)
    annotation_identity['policy_hashes']={name:hashlib.sha256((ROOT/'graphbind'/name).read_bytes()).hexdigest()
        for name in ['region_completion.py','graph_review.py','relation_audit.py','duplicate_audit.py']}
    identity_path=output/'annotation_identity.json'
    if identity_path.exists() and json.loads(identity_path.read_text())!=annotation_identity:
        raise ValueError('Annotation model or policy changed; use a fresh output revision rather than mixing cached stages')
    atomic_json(identity_path,annotation_identity)
    discover_samples(settings, rows, output)
    selected_ids = set(settings.get("only_ids",[r["id"] for r in rows]))
    work_rows = [r for r in rows if r["id"] in selected_ids]
    if {r["id"] for r in work_rows} != selected_ids:
        raise ValueError("Retry IDs must belong to the persisted sample selection")
    ledger = RequestLedger(ROOT / settings["ledger_path"], settings["max_calls"], settings["max_usd"], settings["requests_per_minute"])
    def client(effort):
        return StructuredImageTeacher(TeacherModel(**{**settings["teacher"], "reasoning_effort": effort}), ledger,
            ROOT / settings["cache_dir"], max_output_tokens=settings["max_output_tokens"],
            allow_paid_calls=settings["allow_paid_calls"], timeout=300)
    teacher, labeler = client(settings["teacher"]["reasoning_effort"]), client(settings["crop_reasoning_effort"])

    def process(row):
        started = time.perf_counter()
        image_id = row["id"]
        discovery = json.loads((output / "discovery" / f"{image_id}.json").read_text())
        fingerprint = hashlib.sha256(json.dumps(discovery, sort_keys=True).encode()).hexdigest()
        initial = output / "initial" / f"{image_id}.json"
        if initial.exists():
            result = json.loads(initial.read_text())
            if result["provenance"]["discovery_sha256"] != fingerprint:
                raise ValueError("Saved completion belongs to changed discovery input")
        else:
            print(json.dumps({"stage":"completion_started", "id":image_id}), flush=True)
            result = complete_regions(discovery, teacher, output / "completion" / image_id,
                settings["batch_size"], settings["crop_workers"], labeler,settings.get('compact_context',False))
            atomic_json(initial, result)
        reviewed = output / "reviewed" / f"{image_id}.json"
        if reviewed.exists():
            result = json.loads(reviewed.read_text())
            if result["provenance"]["discovery_sha256"] != fingerprint:
                raise ValueError("Saved review belongs to changed discovery input")
        else:
            print(json.dumps({"stage":"review_started", "id":image_id}), flush=True)
            result = review_animal_age_claims(review_graph(result, teacher), teacher)
            result["provenance"]["source_group"] = row["source_group"]
            result["provenance"]["usage"] = "development_only"
            atomic_json(reviewed, result)
        graph = CompletedGraph.model_validate(result["annotation"])
        validate_coverage(graph, [DiscoveredRegion.model_validate(r) for r in discovery["regions"]])
        if graph.symbols_only() != result["graph"]:
            raise ValueError("Symbolic graph does not match the grounded annotation")
        return {"id":image_id,"regions":len(discovery["regions"]),"nodes":len(graph.nodes),"edges":len(graph.edges),
            "unknow":sum(n.label=="unknow" for n in graph.nodes), "seconds":time.perf_counter()-started}

    successes, failures = [], []
    with ThreadPoolExecutor(max_workers=settings["image_workers"]) as pool:
        futures = {pool.submit(process, row): row for row in work_rows}
        for future in as_completed(futures):
            row = futures[future]
            try:
                result = future.result()
                successes.append(result)
                print(json.dumps({"stage":"completed",**result}), flush=True)
            except Exception as error:
                failure = {"id":row["id"],"type":type(error).__name__,"message":str(error),"traceback":traceback.format_exc()}
                failures.append(failure)
                history = output / "failures" / row["id"] / f"{time.time_ns()}.json"
                atomic_json(history, failure)
                print(json.dumps({"stage":"failed","id":row["id"],"message":str(error)[:300]}), flush=True)
            atomic_json(output / settings.get("status_filename","status.json"), {"completed":successes,"failures":failures,"budget":ledger.summary(),
                "requested":len(work_rows),"settings":settings})
    return {"completed":successes,"failures":failures,"budget":ledger.summary()}


if __name__ == "__main__":
    run_pilot()
