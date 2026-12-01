import json


def pack_context(anchors: dict, regions: list[dict]) -> dict:
    models=sorted({o['model'] for r in regions for o in r['origins']})
    packed=[]
    for region in regions:
        origins=[]
        for origin in region['origins']:
            row=[models.index(origin['model']),origin['score']]
            if origin['label']!=region['label'] or origin['box']!=region['box']:
                row += [origin['label'] if origin['label']!=region['label'] else '=',origin['box'] if origin['box']!=region['box'] else '=']
            origins.append(row)
        packed.append([region['id'],region['label'],region['box'],origins])
    result={'description':anchors['description'],'anchor_fields':['id','label','attributes','region_ids','box'],
        'anchors':[[n[k] for k in ['id','label','attributes','region_ids','box']] for n in anchors['nodes']],
        'edge_fields':['source','target','predicate'],'edges':[[e[k] for k in ['source','target','predicate']] for e in anchors['edges']],
        'models':models,'region_fields':['id','label','box','origins'],'regions':packed,
        'origin_format':'[model_index,score] inherits region label and box; [model_index,score,label,box] overrides them; = inherits the corresponding region value.'}
    extras={r['id']:{k:v for k,v in r.items() if k not in {'id','label','box','origins'}} for r in regions}
    extras={k:v for k,v in extras.items() if v}
    if extras:result['region_extra_fields']=extras
    return result


def unpack_context(packed: dict) -> tuple[dict,list[dict]]:
    anchors={'description':packed['description'],'nodes':[dict(zip(packed['anchor_fields'],r)) for r in packed['anchors']],
        'edges':[dict(zip(packed['edge_fields'],r)) for r in packed['edges']]}
    regions=[]
    for row in packed['regions']:
        region=dict(zip(packed['region_fields'],row));origins=[]
        for origin in region['origins']:
            label=region['label'] if len(origin)==2 or origin[2]=='=' else origin[2]
            box=region['box'] if len(origin)==2 or origin[3]=='=' else origin[3]
            origins.append({'model':packed['models'][origin[0]],'label':label,'score':origin[1],'box':box})
        region['origins']=origins;region.update(packed.get('region_extra_fields',{}).get(region['id'],{}));regions.append(region)
    return anchors,regions


def compact_crop_prompt(prompt: str) -> str:
    prefix,rest=prompt.split('Canonical anchors:\n',1)
    decoder=json.JSONDecoder();anchors,end=decoder.raw_decode(rest)
    markers=['Current regions and provenance:\n','Current numbered regions and all detector provenance:\n']
    marker=next((m for m in markers if m in rest[end:]),None)
    if marker is None:raise ValueError('Missing explicit current-region context marker')
    region_text=rest[end:].split(marker,1)[1]
    regions,end=decoder.raw_decode(region_text)
    return prefix+'Canonical anchors and current region provenance use the lossless table encoding below. Read the field lists and origin_format.\n'+json.dumps(pack_context(anchors,regions),separators=(',',':'))+region_text[end:]
