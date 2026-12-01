"""Produce detailed mug-transfer review grids and predeclare the evaluation controls."""
from hashlib import sha256
import json

from PIL import Image, ImageDraw

from experiments.prepare_genoa_handover import DESTINATION, frame_at
from experiments.probe_contextual_role_target import PROMPT
from graphbind.image_data import atomic_json
from graphbind.relational_features import NativeFeatureContract

REVIEW = DESTINATION/'grip_review'
DETAIL = (594,218,1014,466)
TILE = (195,130)


def run() -> None:
    REVIEW.mkdir(exist_ok=False)
    manifest = DESTINATION/'clip_provenance.json'
    all_clips = json.loads(manifest.read_text())['records']
    clips = [row for row in all_clips if row['item']=='green mug']
    recorded = {'clip_manifest_sha256':sha256(manifest.read_bytes()).hexdigest(),
                'scope':'The green mug is chosen before inspecting activation scores and supports a measurable '
                        'pixel center. Accept only visibly exclusive hand support, with the other hand visibly '
                        'clear. Unknown grip, heavy occlusion and annotated transfer are unscored. Cross the '
                        'two physical holders with two temporal phases (approach and retreat) in the reciprocal '
                        'takes. Do not shift the viewport. Hold out whole participant pairs and calibrate only '
                        'with the remaining families. Test actor effects at equal coarse graph location and '
                        'report residual continuous displacement, coarse RGB and geometry comparisons.',
                'targets':{'primary':'one contextual Qwen prefill activation','prompt':PROMPT,
                           'full_native_contract':NativeFeatureContract().fingerprint(),
                           'full_native_shape':[4,144,2560]},
                'decision':'Require positive absolute FVE, lower family interval above zero for paired contrast '
                           'FVE and for incremental FVE versus actor-blind, and correct actor ordering above '
                           'chance. A geometry-confounded role change does not establish relation-specific '
                           'readiness. The physical lab is a controlled checkpoint before natural transfer.'}
    atomic_json(DESTINATION/'analysis_precommit.json',recorded)
    for clip in clips:
        width,height = TILE
        frames = list(range(round(clip['frames']*.32),round(clip['frames']*.8),2))
        canvas = Image.new('RGB',(6*width,((len(frames)+5)//6)*height),'#eeeeee')
        draw = ImageDraw.Draw(canvas)
        for i,frame in enumerate(frames):
            x,y = i%6*width,i//6*height
            image = Image.fromarray(frame_at(clip['path'],frame)).crop(DETAIL)
            image.thumbnail((width,height-18))
            canvas.paste(image,(x,y+17))
            draw.text((x+3,y+3),f'{clip["family"]} / {clip["configuration"]} / {frame}',fill='#141414')
        canvas.save(REVIEW/f'{clip["family"]}_{clip["configuration"]}.jpg',quality=93)


if __name__=='__main__':
    run()
