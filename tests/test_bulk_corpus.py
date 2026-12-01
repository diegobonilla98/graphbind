import json
from PIL import Image,ImageDraw
from graphbind.bulk_corpus import prepare_corpus


def test_corpus_families_and_splits_are_fixed_before_annotation(tmp_path):
    images=tmp_path/'images';images.mkdir()
    for i in range(5):
        image=Image.new('RGB',(32,32),'white');draw=ImageDraw.Draw(image)
        draw.rectangle((i*3,0,i*3+7,31),fill='black');image.save(images/f'{i}.jpg')
    registry=tmp_path/'families.json';registry.write_text(json.dumps({'0':'edited_original','1':'edited_original'}))
    settings={'image_dir':str(images),'sample_size':5,'seed':17,'exclude_ids':[],'excluded_manifests':[],
        'family_registry_path':str(registry),'near_duplicate_hamming':0,'train_fraction':.8,'val_fraction':.1}
    rows=prepare_corpus(settings,tmp_path,tmp_path/'output');by={r['id']:r for r in rows}
    assert by['0']['source_group']==by['1']['source_group'] and by['0']['split']==by['1']['split']
    assert rows==prepare_corpus(settings,tmp_path,tmp_path/'output')
    assert all(r['review_status']=='unreviewed_by_human' for r in rows)


def test_deferred_crop_stage_queues_every_chunk_before_yielding(tmp_path):
    from graphbind.annotation_client import AwaitingBatch,TeacherModel
    from graphbind.graph_completion import CompletedGraph
    from graphbind.region_completion import GraphProposal,RegionCompletion,complete_regions
    from graphbind.discovery import DiscoveredRegion,RegionOrigin
    from graphbind.image_data import image_sha256
    import pytest
    path=tmp_path/'source.jpg';Image.new('RGB',(32,32),'white').save(path)
    regions=[DiscoveredRegion(id=f'r{i}',box=(.1,.1,.9,.9),origins=[RegionOrigin(model='pf',label='unknow',score=.5,box=(.1,.1,.9,.9))]).model_dump() for i in range(130)]
    class Teacher:
        model=TeacherModel(reasoning_effort='none')
        calls=[]
        def generate(self,prompt,schema,image_path):
            if schema is GraphProposal:
                return GraphProposal(nodes=[],edges=[],description='White image'),{'cache_key':'anchor'}
            assert schema is RegionCompletion
            self.calls.append(image_path)
            raise AwaitingBatch('queued')
    teacher=Teacher()
    with pytest.raises(AwaitingBatch):complete_regions({'image_path':str(path),'image_sha256':image_sha256(path),
        'image_size':[32,32],'regions':regions,'provenance':{}},teacher,tmp_path/'out',workers=2)
    assert len(teacher.calls)==5
