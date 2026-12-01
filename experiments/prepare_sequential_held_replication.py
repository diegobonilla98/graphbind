"""Request only the eight locked held-participant RGB members for review."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import json

from aiohttp import ClientResponseError

from experiments.prepare_sequential_handover_review import (
    ARCHIVES, CAMERA, DESTINATION, MAX_BYTES_PER_VIDEO, RECORD, TASK, contact_sheet, download,
)
from graphbind.image_data import atomic_json


OUT = DESTINATION/'held_replication'
HELD = {'P09_P10':'e313425e3ddd7758159369ff6e85e40d',
        'P11_P12':'feeebbff95f88695d34c2820ba709b91',
        'P15_P16':'9f7f851dddb09fa1eb92c93aef683963',
        'P17_P18':'eed5bb6e7fb75c31e988ec9ee1cbf864',
        'P21_P22':'956259f4c70de84f01affefeb2cb6c6b',
        'P23_P24':'d20814a5e9f845cba49f141b5ba2c509',
        'P27_P28':'704d82735a93feae5dc1b7051fad0233',
        'P29_P30':'f72247fa838d53f1ba7277307fe51f52'}
TIMES = tuple(range(16))


def prepare_pair(pair):
    try:
        clip = download(pair,TASK,OUT,archive_md5=HELD[pair])
        return contact_sheet(clip,OUT,TIMES)
    except (ClientResponseError, OSError, ValueError) as error:
        return {'participant_family':pair,'failure':f'{type(error).__name__}: {error}'}


def run():
    if set(ARCHIVES)&set(HELD):
        raise ValueError('The sequential donor and held participant labels overlap')
    OUT.mkdir(exist_ok=False)
    (OUT/'clips').mkdir()
    protocol = {'source':RECORD,'license':'CC BY 4.0','camera':CAMERA,'task':TASK,
        'archive_md5_as_published':HELD,'donor_families':sorted(ARCHIVES),'review_seconds':TIMES,
        'max_member_bytes':MAX_BYTES_PER_VIDEO,
        'scope':'Hold out all eight Cornell sequential participant pairs excluded from the prior box experiment. '
                'Review the unshelving box transfer at the same camera (right to left). Score fixed graph-only '
                'decoders learned exclusively on the prior four participants. Report the original strict motion '
                'and location eligibility alongside a wider diagnostic. This is within-lab participant transfer. '
                'Neither image targets nor decoder output may select video frames.'}
    lock = OUT/'protocol.json'
    atomic_json(lock,protocol)
    records = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = {pool.submit(prepare_pair,pair):pair for pair in HELD}
        for job in as_completed(jobs):
            records[jobs[job]] = job.result()
            atomic_json(OUT/'clip_progress.json',records)
    result = {'protocol_sha256':sha256(lock.read_bytes()).hexdigest(),
              'records':[records[pair] for pair in HELD]}
    atomic_json(OUT/'clip_provenance.json',result)


if __name__=='__main__':
    run()
