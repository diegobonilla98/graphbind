"""Read selected members of the public CORE4D pose and camera archives."""
from bisect import bisect_right
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
from io import RawIOBase
import json
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
import requests
from PIL import Image, ImageDraw, ImageOps
from scipy.spatial.distance import cdist

from experiments.calibrate_relational_target import OUTPUT
from experiments.prepare_crossed_pose_handover import MAX_POSITION_DELTA, MAX_ROTATION_DEG, MIN_MOTION_COSINE, POSE_SPAN
from experiments.prepare_genoa_handover import frame_at
from graphbind.image_data import atomic_json, image_sha256

OUT = OUTPUT / 'core4d_handover'
REPO = 'https://huggingface.co/datasets/leolyliu/CORE4D'
REVISION = '4c1898662cd455ec200a7cbda8ad787a39eef4ca'
MANUAL = 'https://github.com/leolyliu/CORE4D-Instructions/blob/main/docs/file_definitions.md'
RGB_DIR = 'CORE4D_Real/allocentric_RGB_videos'
MOTION_PATH = 'CORE4D_Real/human_object_motions.zip'
ACTIONS_PATH = 'CORE4D_Real/action_labels.json'
ALIGNMENT_SOURCE = 'https://github.com/leolyliu/CORE4D-Instructions/blob/main/benchmarks/data_processing/utils/time_align.py'
WINDOWS = {'early': (.05, .45), 'late': (.55, .95)}
CADENCE = 3
MAX_MATCHES = 768
CAMERAS = ('camera1', 'camera3')
MAX_CAMERA_GAP_MS = 120.


def resolve(path: str) -> str:
    return f'{REPO}/resolve/{REVISION}/{path}'


def files(session: requests.Session, folder: str) -> dict[str, dict]:
    endpoint = REPO.replace('/datasets/', '/api/datasets/') + f'/tree/{REVISION}/{folder}'
    response = session.get(endpoint, timeout=30)
    response.raise_for_status()
    return {row['path']: row for row in response.json() if row['type'] == 'file'}


class RangeArchive(RawIOBase):
    """Read a single ZIP split into regular files by the release authors."""

    def __init__(self, session: requests.Session, parts: list[dict]):
        super().__init__()
        self.session = session
        self.parts = parts
        self.offsets = [0]
        for part in parts:
            self.offsets.append(self.offsets[-1] + part['size'])
        self.pos = 0
        self.bytes_read = 0
        self.cached_slice = (0, b'')

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        base = {0: 0, 1: self.pos, 2: self.offsets[-1]}[whence]
        if base + offset < 0:
            raise ValueError('ZIP attempted to seek before the archive')
        self.pos = base + offset
        return self.pos

    def read(self, size: int = -1) -> bytes:
        end = self.offsets[-1] if size < 0 else min(self.pos + size, self.offsets[-1])
        if end - self.pos > 64 * 1024**2:
            raise ValueError('Remote ZIP range exceeds 64 MiB')
        start_cached, cached = self.cached_slice
        if start_cached <= self.pos <= end <= start_cached + len(cached):
            result = cached[self.pos - start_cached:end - start_cached]
            self.pos = end
            return result
        start, requested_end = self.pos, end
        if end > start:
            end = min(self.offsets[-1], max(end, start + 16384))
        blocks = []
        while self.pos < end:
            part_number = bisect_right(self.offsets, self.pos) - 1
            part = self.parts[part_number]
            offset = self.offsets[part_number]
            stop = min(end, self.offsets[part_number + 1])
            first, last = self.pos - offset, stop - offset - 1
            expected = f'bytes {first}-{last}/{part["size"]}'
            # Vary the first URL by range as the signed redirect can be range-bound.
            url = f'{resolve(part["path"])}?download=true&gb_range={first}-{last}'
            with self.session.get(url, headers={'Range': f'bytes={first}-{last}'},
                                  stream=True, timeout=(10, 60)) as response:
                response.raise_for_status()
                if response.status_code != 206 or response.headers.get('Content-Range') != expected:
                    raise ValueError(f'Expected an exact byte range from {part["path"]}: {expected}')
                block = response.content
                if len(block) != stop - self.pos:
                    raise ValueError(f'Incomplete byte range from {part["path"]}')
            self.bytes_read += len(block)
            blocks.append(block)
            self.pos = stop
        result = b''.join(blocks)
        self.cached_slice = (start, result)
        self.pos = requested_end
        return result[:requested_end - start]


def release(session: requests.Session) -> tuple[dict, list[dict], dict, str]:
    action_data = session.get(resolve(ACTIONS_PATH), timeout=30)
    action_data.raise_for_status()
    actions = action_data.json()
    rgb_parts = sorted(files(session, RGB_DIR).values(), key=lambda row: row['path'])
    if len(rgb_parts) != 10 or [r['path'][-2:] for r in rgb_parts] != [f'{i:02}' for i in range(10)]:
        raise ValueError('Pinned RGB archive has an unexpected split layout')
    motion = files(session, 'CORE4D_Real')[MOTION_PATH]
    return actions, rgb_parts, motion, sha256(action_data.content).hexdigest()


def sequence_members(archive: ZipFile) -> dict[str, list[str]]:
    output: dict[str, list[str]] = {}
    for member in archive.namelist():
        match = re.search(r'(?:^|/)(\d{8}(?:_\d+)?/\d{3})/', member)
        if match and not member.endswith('/'):
            output.setdefault(match.group(1), []).append(member)
    return output


def inventory() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    with requests.Session() as session:
        actions, parts, motion, action_hash = release(session)
        with RangeArchive(session, parts) as rgb, ZipFile(rgb) as rgb_zip, \
                RangeArchive(session, [motion]) as poses, ZipFile(poses) as pose_zip:
            rgb_members, motion_members = sequence_members(rgb_zip), sequence_members(pose_zip)
            cases = {key: {'action': value, 'camera_members': rgb_members.get(key, []),
                           'motion_members': motion_members.get(key, [])}
                     for key, value in actions.items() if value.startswith(('pass1_', 'pass2_'))}
            result = {'revision': REVISION, 'repo': REPO, 'source_manual': MANUAL,
                      'action_sha256': action_hash, 'rgb_parts': parts, 'v1_motion_archive': motion,
                      'cases': cases, 'rgb_archive_size': rgb.offsets[-1],
                      'motion_archive_size': poses.offsets[-1],
                      'rgb_index_bytes_read': rgb.bytes_read, 'motion_index_bytes_read': poses.bytes_read}
    atomic_json(OUT / 'archive_index.json', result)
    return result


def motion_members(motion: dict, cases: dict) -> list[dict]:
    output = []
    with requests.Session() as session, RangeArchive(session, [motion]) as stream, ZipFile(stream) as archive:
        for key, case in cases.items():
            name_to_member = {name.rsplit('/', 1)[-1]: name for name in case['motion_members']}
            folder = OUT / 'motion' / key
            folder.mkdir(parents=True, exist_ok=True)
            row = {'sequence': key, 'action': case['action'], 'data': {}}
            for basename in ('object_metadata.json', 'smooth_objposes.npy', 'aligned_frame_ids.txt'):
                where, member = folder / basename, name_to_member[basename]
                info = archive.getinfo(member)
                try:
                    blob = archive.read(info)
                    where.write_bytes(blob)
                    row['data'][basename] = {'path': str(where), 'member': member, 'size': len(blob),
                                             'sha256': sha256(blob).hexdigest(), 'crc32': f'{info.CRC:08x}'}
                except (ValueError, OSError, requests.RequestException) as error:
                    row['failure'] = str(error)
                    break
            output.append(row)
    return output


def phase_poses(poses: np.ndarray, phase: str) -> tuple[np.ndarray, np.ndarray]:
    low, high = WINDOWS[phase]
    indices = np.arange(int(low * len(poses)), int(high * len(poses)), CADENCE)
    selected = poses[indices]
    valid = (np.isfinite(selected).all((1, 2)) &
             (np.abs(np.linalg.det(selected[:, :3, :3]) - 1.) < 1e-3) &
             (np.linalg.norm(selected[:, :3, 3], axis=1) > .1))
    return indices[valid], selected[valid]


def crossings(left: tuple[np.ndarray, np.ndarray], right: tuple[np.ndarray, np.ndarray], *,
              review_limit: int | None = 3, pose_limit: int | None = MAX_MATCHES) -> dict:
    li, lpose = left
    ri, rpose = right
    center_l, center_r = lpose[:, :3, 3], rpose[:, :3, 3]
    distances = cdist(center_l, center_r)
    inner = np.einsum('aij,bij->ab', lpose[:, :3, :3], rpose[:, :3, :3])
    angles = np.degrees(np.arccos(np.clip((inner - 1.) / 2., -1., 1.)))
    a, b = np.nonzero((distances <= MAX_POSITION_DELTA) & (angles <= MAX_ROTATION_DEG))
    total = len(a)
    order = np.lexsort((angles[a, b], distances[a, b]))[:pose_limit]
    a, b = a[order], b[order]
    min_move, max_move = POSE_SPAN
    left_moves = cdist(center_l, center_l)
    right_moves = cdist(center_r, center_r)
    accepted = []
    for first in range(len(a)-1):
        tail = slice(first+1, None)
        length_a = left_moves[a[first], a[tail]]
        length_b = right_moves[b[first], b[tail]]
        good_span = ((length_a >= min_move) & (length_b >= min_move) &
                     (length_a <= max_move) & (length_b <= max_move) &
                     (np.abs(length_a-length_b) <= np.maximum(.025, .35*np.minimum(length_a, length_b))) &
                     (np.abs(li[a[tail]]-li[a[first]]) >= CADENCE) &
                     (np.abs(ri[b[tail]]-ri[b[first]]) >= CADENCE))
        local = np.flatnonzero(good_span)
        second = local + first + 1
        move_a = center_l[a[second]] - center_l[a[first]]
        move_b = center_r[b[second]] - center_r[b[first]]
        alignments = (move_a*move_b).sum(1) / (length_a[local]*length_b[local])
        for pos in np.flatnonzero(alignments >= MIN_MOTION_COSINE):
            pair = [first, second[pos]]
            rank = max(distances[a[pair], b[pair]])
            accepted.append((rank, pair, [length_a[local[pos]], length_b[local[pos]]], alignments[pos]))
    shortlist = []
    for _, pair, spans, alignment in sorted(accepted, key=lambda row: row[0]):
        index_a, index_b = a[pair], b[pair]
        frames = np.stack((li[index_a], ri[index_b]), axis=1)
        if review_limit is not None and any(np.abs(np.array(old['track_rows']) - frames).sum() < 12 for old in shortlist):
            continue
        shortlist.append({'track_rows': frames.tolist(), 'distance_m': distances[index_a, index_b].tolist(),
                          'angle_deg': angles[index_a, index_b].tolist(), 'same_holder_shift_m': spans,
                          'parallel_motion_cosine': alignment})
        if len(shortlist) == review_limit:
            break
    return {'window_frames': [len(li), len(ri)], 'pose_matches': total, 'pose_matches_considered': len(a),
            'crosses': len(accepted), 'shortlist': shortlist}


def screen(index: dict) -> dict:
    cases = {key: case for key, case in index['cases'].items()
             if len(case['motion_members']) == 5 and len(case['camera_members']) >= 8}
    atomic_json(OUT / 'screen_protocol.json', {
        'revision': REVISION, 'alignment_source': ALIGNMENT_SOURCE, 'cases': list(cases), 'windows': WINDOWS,
        'motion_stride': CADENCE, 'cross_holder_max_m': MAX_POSITION_DELTA, 'cross_holder_max_deg': MAX_ROTATION_DEG,
        'same_holder_pose_span_m': POSE_SPAN, 'motion_cosine': MIN_MOTION_COSINE,
        'maximum_ranked_pose_matches': MAX_MATCHES,
        'scope': 'Nominate same-take early-vs-late and reciprocal same-phase matches from rigid poses. '
                 'Action labels and windows do not prove sole contact. Use two actual camera views for that check. '
                 'Group by recording day for candidate selection and verify distinct participant pairs before any fit.'})
    case_list = list(cases)
    records = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(motion_members, index['v1_motion_archive'], {k: cases[k] for k in case_list[i::6]})
                   for i in range(6)]
        for task in as_completed(futures):
            records.extend(task.result())
            atomic_json(OUT / 'motion_reads.json', sorted(records, key=lambda row: row['sequence']))

    blocks, arrays = {}, {}
    for row in records:
        if 'failure' in row:
            continue
        seq = row['sequence']
        poses = np.load(row['data']['smooth_objposes.npy']['path'], allow_pickle=False)
        aligned = np.loadtxt(row['data']['aligned_frame_ids.txt']['path'], delimiter=',', dtype=np.int64, ndmin=2)
        if poses.ndim != 3 or poses.shape[1:] != (4, 4) or aligned.shape[0] != len(poses) or aligned.shape[1] < 4:
            raise ValueError(f'Rigid poses disagree with camera alignment for {seq}: {poses.shape}, {aligned.shape}')
        item = json.loads(Path(row['data']['object_metadata.json']['path']).read_text())['obj_name']
        row['object'] = item
        arrays[seq] = {phase: phase_poses(poses, phase) for phase in WINDOWS}
        day = seq.split('/')[0]
        direction = row['action'].split('_')[0]
        blocks.setdefault((day, item), {'pass1': [], 'pass2': []})[direction].append(seq)
    atomic_json(OUT / 'motion_reads.json', sorted(records, key=lambda row: row['sequence']))
    results = []
    for (day, obj), takes in sorted(blocks.items()):
        for seq in sorted(takes['pass1'] + takes['pass2']):
            result = crossings(arrays[seq]['early'], arrays[seq]['late'])
            early_holder = 1 if cases[seq]['action'].startswith('pass1_') else 2
            results.append({'day':day, 'object': obj, 'sequences': [seq, seq], 'phases': ['early','late'],
                            'hypothesized_holder': [early_holder, 3-early_holder], **result})
        for first in sorted(takes['pass1']):
            for second in sorted(takes['pass2']):
                for phase in WINDOWS:
                    result = crossings(arrays[first][phase], arrays[second][phase])
                    results.append({'day':day, 'object': obj, 'sequences': [first, second], 'phases': [phase, phase],
                                    'hypothesized_holder': [1,2] if phase=='early' else [2,1], **result})
    summary = {'action_sequences': len(index['cases']), 'indices_with_motion_and_two_cameras': len(cases),
               'successful_motion_reads': len(arrays), 'comparisons': len(results), 'case_results': results}
    atomic_json(OUT / 'pose_shortlist.json', summary)
    return summary


def review_selection(summary: dict, index: dict) -> list[dict]:
    by_day = {}
    for row in summary['case_results']:
        if not row['shortlist']:
            continue
        if any(not all(any(f'/{camera}/color.mp4' in member
                           for member in index['cases'][sequence]['camera_members']) for camera in CAMERAS)
               for sequence in row['sequences']):
            continue
        best = max(row['shortlist'][0]['distance_m'])
        by_day.setdefault(row['day'], []).append((best, row))
    selected = []
    for day, options in sorted(by_day.items()):
        options.sort(key=lambda entry: (entry[0], entry[1]['sequences'], entry[1]['phases']))
        selected.append(options[0][1] | {'day': day})
    return selected


def review_frames(selected: list[dict], index: dict, folder: Path = OUT / 'camera_review',
                  cached_dir: Path | None = None) -> dict:
    import cv2

    folder.mkdir(exist_ok=True)
    atomic_json(folder / 'selection.json', {'selected': selected, 'cameras': CAMERAS,
                'maximum_camera_gap_ms': MAX_CAMERA_GAP_MS,
                'selection': 'Best-ranked two-pose proposal per recording day, before opening any RGB clips.'})
    sequence_rows = {r['sequence']: r for r in json.loads((OUT / 'motion_reads.json').read_text())}
    pending = []
    with requests.Session() as session, RangeArchive(session, index['rgb_parts']) as stream, ZipFile(stream) as archive:
        for row in selected:
            case_folder = folder / row['day']
            case_folder.mkdir(exist_ok=True)
            videos = {}
            try:
                for sequence in dict.fromkeys(row['sequences']):
                    aligned = np.loadtxt(sequence_rows[sequence]['data']['aligned_frame_ids.txt']['path'],
                                         delimiter=',', dtype=np.int64, ndmin=2)
                    members = index['cases'][sequence]['camera_members']
                    for camera in CAMERAS:
                        video_name = next(name for name in members if name.endswith(f'/{camera}/color.mp4'))
                        stamp_name = next(name for name in members if name.endswith(f'/{camera}/timestamp.txt'))
                        metadata = archive.getinfo(video_name)
                        stamps = np.fromstring(archive.read(stamp_name).decode().strip(), sep=',', dtype=np.int64)
                        if not len(stamps) or np.any(np.diff(stamps) < 0):
                            raise ValueError(f'Timestamps are missing or out of order for {sequence} {camera}')
                        clipfile = f'{sequence.replace("/", "_")}_{camera}.mp4'
                        local = case_folder / clipfile
                        if cached_dir is not None and (cached_dir / row['day'] / clipfile).exists():
                            local = cached_dir / row['day'] / clipfile
                        if not local.exists():
                            temp = local.with_suffix('.part')
                            with temp.open('wb') as dest, archive.open(metadata) as src:
                                while block := src.read(4 * 1024**2):
                                    dest.write(block)
                            temp.replace(local)
                        elif local.stat().st_size != metadata.file_size:
                            raise ValueError(f'Cached clip size differs from archive {video_name}')
                        cap = cv2.VideoCapture(str(local))
                        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                        cap.release()
                        if count != len(stamps):
                            raise ValueError(f'{sequence} {camera} has {count} video frames and {len(stamps)} timestamps')
                        col = int(camera[-1]) - 1
                        videos[sequence, camera] = {
                            'archive_member': video_name, 'clip': str(local), 'sha256': image_sha256(local),
                            'crc32': f'{metadata.CRC:08x}', 'frames': aligned[:, col], 'stamps': stamps}
                checks = []
                for option_index, option in enumerate(row['shortlist']):
                    points = [(sequence, int(track_row)) for frame_pair in option['track_rows']
                              for sequence, track_row in zip(row['sequences'], frame_pair, strict=True)]
                    dates = []
                    for seq, track in points:
                        frame_times = []
                        for camera in CAMERAS:
                            clip = videos[seq, camera]
                            frame = int(clip['frames'][track])
                            if frame < 0 or frame >= len(clip['stamps']):
                                raise ValueError(f'Invalid alignment frame {frame} for {seq} {camera}')
                            frame_times.append(int(clip['stamps'][frame]))
                        dates.append(frame_times)
                    gaps = [abs(a-b) / 1e6 for a,b in dates]
                    check = {'option': option_index, 'max_camera_gap_ms': max(gaps), 'camera_gaps_ms': gaps, 'frames': []}
                    checks.append(check)
                    if max(gaps) > MAX_CAMERA_GAP_MS:
                        continue
                    board = Image.new('RGB', (1600, 620), 'white')
                    pen = ImageDraw.Draw(board)
                    for y, camera in enumerate(CAMERAS):
                        for x, (seq, track) in enumerate(points):
                            clip = videos[seq, camera]
                            f = int(clip['frames'][track])
                            path = case_folder / f'{seq.replace("/", "_")}_{camera}_{f:04}.png'
                            if not path.exists():
                                Image.fromarray(frame_at(clip['clip'], f)).save(path)
                            with Image.open(path) as photo:
                                board.paste(ImageOps.contain(photo, (396, 282)), (400*x+2, 310*y+22))
                            pen.text((400*x+2, 310*y+4), f'pose {x//2+1} | {seq} | {camera} | frame {f}', fill='black')
                            check['frames'].append({'sequence': seq, 'track_frame': track, 'camera': camera, 'rgb_frame': f,
                                                    'path': str(path), 'sha256': image_sha256(path)})
                    sheet = case_folder / f'option_{option_index + 1}.jpg'
                    board.save(sheet, quality=95)
                    check['sheet'] = str(sheet)
                pending.append(row | {'checks': checks, 'video_receipts': [
                    {key: value for key, value in clip.items() if key not in ('frames', 'stamps')}
                    for clip in videos.values()]})
            except (OSError, ValueError, requests.RequestException) as error:
                pending.append(row | {'failure': str(error)})
            atomic_json(folder / 'review_manifest.json', {'source_revision': REVISION, 'candidates': pending,
                        'rgb_range_bytes_read': stream.bytes_read, 'status': 'preparing'})
    result = {'source_revision': REVISION, 'candidates': pending, 'rgb_range_bytes_read': stream.bytes_read,
              'status': 'awaiting_visual_contact_review'}
    atomic_json(folder / 'review_manifest.json', result)
    return result


def complete_geometric_review() -> dict:
    index = json.loads((OUT / 'archive_index.json').read_text())
    screen_result = json.loads((OUT / 'pose_shortlist.json').read_text())
    source = [row for row in screen_result['case_results']
              if row['crosses'] or row['pose_matches'] != row['pose_matches_considered']]
    checked = []
    for row in source:
        left, right = (phase_poses(np.load(OUT / 'motion' / seq / 'smooth_objposes.npy', allow_pickle=False), phase)
                       for seq, phase in zip(row['sequences'], row['phases'], strict=True))
        replay = crossings(left, right, review_limit=None, pose_limit=None)
        if replay['pose_matches'] != row['pose_matches'] or replay['crosses'] < row['crosses']:
            raise ValueError(f'Uncapped replay disagrees with the recorded motion screen: {row["sequences"]}')
        checked.append(row | replay)
    atomic_json(OUT / 'uncapped_pose_replay.json', {'comparisons_recomputed': checked})
    selected = []
    for row in checked:
        options = row['shortlist']
        if len(options) <= 64:
            if options:
                selected.append(row)
            continue
        frequency = Counter((column, frames[column]) for option in options
                            for frames in option['track_rows'] for column in (0, 1))
        common = [anchor for anchor, count in frequency.items() if count == len(options)]
        if not common:
            raise ValueError(f'Extensive review for {row["sequences"]} has no shared anchor across all quartets')
        # A visually invalid universal anchor rules out every quartet containing it.
        selected.append(row | {'shortlist': options[:1], 'universal_review_anchors': common})
    return review_frames(selected, index, folder=OUT / 'camera_review_confirmation', cached_dir=OUT / 'camera_review')


if __name__ == '__main__':
    index = inventory()
    result = screen(index)
    print(f'{result["successful_motion_reads"]} sequences screened across {result["comparisons"]} comparisons')
