"""Finish missing pose screens from the retained archive receipts."""
import json
from pathlib import Path
from zipfile import ZipFile

from aiohttp import ClientResponseError
import fsspec
import numpy as np

from experiments import prepare_crossed_pose_handover as screen
from graphbind.image_data import atomic_json, image_sha256

RUNS = {'crossed_item_pose_remaining_objects':'double','crossed_item_pose_single':'single'}


def retry():
    template = np.load(screen.DESTINATION/'phase_reference_masks.npy')
    deferred = False
    with fsspec.open(screen.ARCHIVE,block_size=8*2**20,cache_type='blockcache',
                     cache_options={'maxblocks':12},timeout=30) as stream, ZipFile(stream) as archive:
        for name,mode in RUNS.items():
            screen.OUT = screen.DESTINATION/name
            locked = screen.OUT/'shortlist.json'
            original = json.loads(locked.read_text())['records']
            by_key = {(r['family'],r['item']):r for r in original}
            for key,row in sorted(by_key.items()):
                if '429' not in row.get('fetch_failure','') or deferred:
                    continue
                try:
                    by_key[key] = screen.investigate(archive,template,*key,take_mode=mode)
                except ClientResponseError as error:
                    by_key[key] = {'family':key[0],'item':key[1],'fetch_failure':str(error)}
                    if error.status==429:
                        deferred = True
                except (OSError,KeyError,ValueError) as error:
                    by_key[key] = {'family':key[0],'item':key[1],'fetch_failure':f'{type(error).__name__}: {error}'}
                atomic_json(screen.OUT/'retry_progress.json',{
                    'source_sha256':image_sha256(locked),'rate_limit_deferred':deferred,
                    'records':[by_key[r['family'],r['item']] for r in original]})
            atomic_json(screen.OUT/'recovered_shortlist.json',{
                'first_screen_sha256':image_sha256(locked),'rate_limit_deferred':deferred,
                'records':[by_key[r['family'],r['item']] for r in original]})


if __name__=='__main__':
    retry()
