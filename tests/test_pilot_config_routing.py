import json
from experiments import create_dataset_pilot as pipeline


def test_economy_config_stays_in_its_own_namespace_for_every_stage(tmp_path,monkeypatch):
    config=tmp_path/'economy.json';output=tmp_path/'economy_output';output.mkdir()
    config.write_text(json.dumps({'output_dir':str(output),'sample_size':1}))
    calls=[]
    def stage(name):
        def run(path):
            calls.append((name,path))
            if name=='run_pilot':return {'failures':[]}
            if name=='run_finalize':(output/'finalized_audit.json').write_text(json.dumps({'failures':[],'completed':1}))
            if name=='export_pilot':return {'images':[{'id':'sample'}]}
            if name=='build_viewer':return output/'inspector.html'
        return run
    names=['run_pilot','run_finalize','run_ownership_audit','run_canonical_audit','run_audit','export_pilot','build_viewer']
    for name in names:monkeypatch.setattr(pipeline,name,stage(name))
    assert len(pipeline.create_pilot(config)['images'])==1
    assert calls==[(name,config) for name in names]
