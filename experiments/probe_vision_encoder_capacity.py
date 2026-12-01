"""Retest the locked natural panel with the available larger DINOv3 checkpoint."""
import time

import torch

from experiments.calibrate_relational_target import OUTPUT
from experiments.probe_contextual_role_replication import locked_panel
from experiments.probe_contextual_role_target import graph_inputs
from experiments.probe_scoped_role_readout import scoped_kernels
from experiments.probe_vision_encoder_transfer import (
    BRANCHES, FIXED_PATCH, OUT as ORIGINAL, collect, evaluate, source_row,
)
from graphbind.image_data import atomic_json, image_sha256


OUT = OUTPUT/'vision_encoder_capacity'
SPEC = ('facebook/dinov3-vit7b16-pretrain-lvd1689m','b80367753773648a6793235ab9c65cdbb029506f',4096)


def run():
    OUT.mkdir(exist_ok=False)
    start = time.monotonic()
    panel,protocol = locked_panel()
    graphs,foils = graph_inputs(panel)
    kernels = scoped_kernels(graphs,foils,len(panel.train),scopes=BRANCHES)
    source = ORIGINAL/'dinov3_small/replication.json'
    registry = {r['provenance']['image_sha256']:source_row(panel,r) for r in panel.rows}
    atomic_json(OUT/'protocol.json',{'model':SPEC,'fixed_patch':FIXED_PATCH,
        'small_result_sha256':image_sha256(source),'panel_sha256':image_sha256(panel.manifest),
        'scope':'Keep the exact existing natural replication study, graph readouts, fixed view and gates. '
                'Change only the encoder checkpoint, which changes architecture and native channel count. '
                'The held panel is reused from the preceding small-encoder test. Record every target.'})
    cache = collect(SPEC,registry,OUT)
    torch.cuda.empty_cache()
    atomic_json(OUT/'state.json',{'stage':'scoring'})
    scores = evaluate(panel,torch.stack(list(cache.values())),protocol,kernels)
    atomic_json(OUT/'result.json',{'scores':scores,'seconds':time.monotonic()-start})
    atomic_json(OUT/'state.json',{'stage':'completed'})


if __name__=='__main__':
    torch.set_num_threads(8)
    run()
