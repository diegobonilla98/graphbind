"""Find supplied hand ownership and holding chains in the external training data."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from experiments.calibrate_relational_target import OUTPUT
from graphbind.image_data import atomic_json

SOURCE = Path(__file__).resolve().parents[1]/'data/pretraining/external_v1'
DESTINATION = OUTPUT/'hand_role_supervision_audit.json'
HANDS = {'hand','hands','left hand','right hand'}
PEOPLE = {'person','man','woman','boy','girl','child','baby','lady','guy',
          'player','surfer','catcher','skateboarder','worker','skater','chef','batter'}


def audit(split):
    path = SOURCE/f'{split}.jsonl'
    grouped = defaultdict(lambda:defaultdict(set))
    explicit = []
    digest = sha256()
    with path.open('rb') as stream:
        for raw in stream:
            digest.update(raw)
            row = json.loads(raw)
            source = row['provenance']['dataset']
            h = row['provenance']['image_sha256']
            truth = {(edge['source'],edge['predicate'],edge['target']) for edge in row['graph']['edges']
                     if edge['status']=='present'}
            labels = {n['id']:n['label'] for n in row['graph']['nodes']}
            owners = {(u,v) for u,p,v in truth if p in ('of','part of') and labels[u] in HANDS}
            holding = {(u,v) for u,p,v in truth if p=='holding'}
            grouped[source]['all_images'].add(h)
            if holding:
                grouped[source]['holding_images'].add(h)
            for label in {labels[v] for _,v in owners}:
                grouped[source][f'hand owned by {label}'].add(h)
            person_of_hand = {(u,v) for u,v in owners if labels[v] in PEOPLE}
            if person_of_hand:
                grouped[source]['explicit human hand ownership'].add(h)
            owner_ids = {person for _,person in person_of_hand}
            if any(person in owner_ids for person,_ in holding):
                grouped[source]['human holder has an explicitly owned hand'].add(h)
                if len(owner_ids)>1:
                    grouped[source]['human holder and another hand owner in one graph'].add(h)
            for hand,person in sorted(person_of_hand):
                for u,p,v in sorted(truth):
                    if u!=hand or p not in ('holding','touching') or v==person:
                        continue
                    explicit.append({'record':row['id'],'image_sha256':h,'source':source,'hand':hand,'person':person,
                        'person_label':labels[person],'predicate':p,'item':v,'item_label':labels[v],
                        'same_person_holds_same_item_is_explicit':(person,v) in holding})
    per_source = {k:{key:len(ids) for key,ids in sorted(values.items())} for k,values in grouped.items()}
    return {'file':str(path),'sha256':digest.hexdigest(),'unique_images_by_source':per_source,
            'explicit_hand_contact_counts':dict(Counter(r['source'] for r in explicit)), 'explicit_hand_contacts':explicit}


def run():
    output = {'scope':'Read-only audit of registered TRAIN and validation manifests. Same-record, explicitly '
        'annotated positive endpoints only. Ownership and holding are not inferred from box overlap. '
        'An owned hand on a holder does not identify the interacting hand unless that directed contact is supplied. '
        'Counts are restricted to the declared endpoint categories and do not measure real-world prevalence.',
        'singular_human_labels':sorted(PEOPLE),'hand_labels':sorted(HANDS),'train':audit('train'),'validation':audit('val')}
    atomic_json(DESTINATION,output)
    return output


if __name__=='__main__':
    print(json.dumps(run(),indent=2))
