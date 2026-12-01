"""Prepare a full-frame, larger-item extension of the Genoa role test."""
from hashlib import sha256
import json

from PIL import Image, ImageDraw

from experiments.prepare_genoa_handover import DESTINATION, frame_at
from experiments.probe_contextual_role_target import PROMPT
from graphbind.image_data import atomic_json
from graphbind.relational_features import NativeFeatureContract

OUTPUT = DESTINATION/'blue_pillow'
ITEM = 'blue pillow'
CONFIGURATIONS = (6,22)
REVIEW_CROP = (428,223,1070,580)
TILE = (212,137)


def run() -> None:
    OUTPUT.mkdir(exist_ok=False)
    review = OUTPUT/'grip_review'
    review.mkdir()
    manifest = DESTINATION/'clip_provenance.json'
    clips = [r for r in json.loads(manifest.read_text())['records'] if r['item']==ITEM]
    atomic_json(OUTPUT/'analysis_precommit.json',{
        'clip_manifest_sha256':sha256(manifest.read_bytes()).hexdigest(),
        'item':ITEM,'configurations':CONFIGURATIONS,'native_contract':NativeFeatureContract().fingerprint(),
        'context_prompt':PROMPT,'near_displacement_threshold_px':32,
        'visibility_gate':'Holder must be visibly and solely supporting the item. Ambiguous or dual contact is '
                          'excluded before running either encoder. Both original directions and both phases are required.',
        'analysis':'Only the unchanged camera view passes to the encoder. Two people, exact same item and readable '
                   'location, with held-participant folds. Report all-frame and near same-location results, fixed '
                   'image-only holder choice, geometry and coarse RGB, and an actor-blind reconstruction control. '
                   'The larger item differs in grasp and appearance, so this is an object replication, not a '
                   'causal size manipulation. The phase and displacement rules match the mug comparison.',
        'gate':'Require meaningful positive bound-minus-blind and paired reconstruction gains with positive family '
               'intervals, and above-chance actor ordering beyond the geometry control for the closest pairs.'})
    for row in clips:
        width,height = TILE
        frames = list(range(round(row['frames']*.30),round(row['frames']*.83),2))
        canvas = Image.new('RGB',(6*width,((len(frames)+5)//6)*height),'#f2f2ef')
        draw = ImageDraw.Draw(canvas)
        for i,frame in enumerate(frames):
            x,y = i%6*width,i//6*height
            photo = Image.fromarray(frame_at(row['path'],frame)).crop(REVIEW_CROP)
            photo.thumbnail((width,height-19))
            canvas.paste(photo,(x,y+19))
            draw.text((x+4,y+4),f'{row["family"]} / {row["configuration"]} / {frame}',fill='#141414')
        canvas.save(review/f'{row["family"]}_{row["configuration"]}.jpg',quality=94)


if __name__=='__main__':
    run()
