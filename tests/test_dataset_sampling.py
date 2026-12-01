from PIL import Image
import pytest
from experiments.dataset_pilot import select_samples


def test_selection_is_seeded_excludes_pilot_and_keeps_byte_duplicates_together(tmp_path):
    images=tmp_path/'images';images.mkdir();output=tmp_path/'output'
    for name,color in [('a','red'),('b','blue'),('c','green'),('old','yellow')]:
        Image.new('RGB',(12,12),color).save(images/f'{name}.jpg')
    (images/'a_copy.jpg').write_bytes((images/'a.jpg').read_bytes())
    settings={'image_dir':str(images),'sample_size':3,'seed':17,'exclude_ids':['old']}
    rows=select_samples(settings,output)
    assert len(rows)==3 and len({r['image_sha256'] for r in rows})==3
    assert all(r['id']!='old' and r['usage']=='development_only' for r in rows)
    assert rows==select_samples(settings,output)
    Image.new('RGB',(12,12),'white').save(rows[0]['image_path'])
    with pytest.raises(ValueError,match='changed'):
        select_samples(settings,output)
