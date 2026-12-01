from graphbind.prompt_packing import pack_context, unpack_context


def test_compact_context_preserves_all_graph_and_detector_information():
    box=[.1,.1,.8,.9]
    anchors={'description':'A branch.','nodes':[{'id':'a_branch','label':'branch','attributes':['brown'],
        'region_ids':[],'box':box}],'edges':[]}
    regions=[{'id':'r1','label':'branch','box':box,'eligible_alias_ids':['a_branch'],'origins':[
        {'model':'yolo','label':'branch','score':.7,'box':box},
        {'model':'pf','label':'unknow','score':1.1,'box':[.11,.1,.8,.9]}]}]
    assert unpack_context(pack_context(anchors,regions))==(anchors,regions)
