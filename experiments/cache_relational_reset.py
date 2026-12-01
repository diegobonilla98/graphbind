from pathlib import Path
import json
import time
import torch
from graphbind.image_data import atomic_json
from graphbind.latent_graph_lm import LatentGraphLM
from graphbind.pretraining_pilot import PilotNotifications, ram_snapshot
from graphbind.relational_data import controlled_reset_suite, prepare_reset_selection, restore_registered_pixels, reset_vocabulary
from graphbind.relational_features import NativeFeatureContract, NativeFeatureRecord, extract_native_features

CONFIG = Path(__file__).resolve().parents[1] / 'configs/relational_reset.json'


def cache(settings: dict, selected_families: int | None = None, include_final: bool = True) -> dict:
    torch.set_num_threads(settings['cpu_threads']);torch.set_float32_matmul_precision('high')
    output=Path(settings['output_dir']);output.mkdir(parents=True,exist_ok=True)
    selection=prepare_reset_selection(settings);controlled=controlled_reset_suite(settings)
    atomic_json(output/'vocabulary.json',reset_vocabulary(settings))
    selected=selection['families']['train'][:selected_families]
    rows=[row for name,values in selection['splits'].items() for row in values
        if (name!='train' or row['source_group'] in selected) and (include_final or name!='final')]
    notifier=PilotNotifications(output,settings['telegram']);started=time.monotonic()
    notifier.send(f'GraphBind relational reset: restoring exact registered pixels for {len(rows)} natural source records. Controlled families stay separate. No optimizer or paid annotations in this cache stage.')
    pixels=restore_registered_pixels(rows,output)
    rows.extend(row for values in controlled.values() for row in values)
    unique={row['provenance']['image_sha256']:row for row in rows}
    contract=NativeFeatureContract()
    controller=LatentGraphLM(settings['model_id'],settings['revision'],local_model_path=settings['local_model_path'],max_pixels=contract.image_side**2)
    cache_root=output/'native_features';cache_root.mkdir(exist_ok=True)
    last=0.;extraction_started=time.monotonic()
    try:
        for index,(digest,row) in enumerate(unique.items()):
            target=cache_root/f'{digest}.pt'
            if target.exists():
                record=NativeFeatureRecord.load(target,contract)
                if record.image_sha256!=digest:raise ValueError('Native cache digest differs from source registry')
            else:
                picture=Path(row['image_path']) if row['provenance']['dataset']=='procedural_controlled_only' else pixels[digest]
                extract_native_features(controller,picture,contract).save(target)
            done=index+1;elapsed=time.monotonic()-started
            if time.monotonic()-last>60 or done==len(unique):
                state={'stage':'frozen_native_feature_cache','completed':done,'images':len(unique),'seconds':elapsed,
                    'eta_seconds':(len(unique)-done)*(time.monotonic()-extraction_started)/done,
                    'rate_scope':'Native extraction/cache validation only; one-time pixel restoration is excluded from ETA.',
                    'contract_checksum':contract.fingerprint(),**ram_snapshot()}
                atomic_json(output/'cache_state.json',state);print(json.dumps(state),flush=True)
                notifier.send(f'GraphBind native feature cache {done}/{len(unique)}, ETA {state["eta_seconds"]/60:.1f} min. Four native feature levels, fixed384 grid; exact same package feeds parser and target. No truncation.')
                last=time.monotonic()
        state={'stage':'completed','images':len(unique),'seconds':time.monotonic()-started,'contract_checksum':contract.fingerprint()}
        atomic_json(output/'cache_state.json',state)
        return state
    finally:notifier.close()


if __name__=='__main__':
    cache(json.loads(CONFIG.read_text()))
