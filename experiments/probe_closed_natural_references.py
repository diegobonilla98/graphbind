"""Test a finite pointer vocabulary and a separately supplied-inventory edge diagnostic."""
from importlib.metadata import version
import json

import torch
from transformers import AutoTokenizer, StoppingCriteria, StoppingCriteriaList

from experiments.calibrate_relational_target import OUTPUT, SOURCE
from experiments.probe_natural_inventory_count import (DESTINATION as COUNTS, fixed_count_schema,
                                                       load_indexed_checkpoint)
from experiments.train_natural_readiness_parser import ARM, TOKEN_BUDGET, role_evidence
from experiments.train_relational_residual import SETTINGS
from graphbind.image_data import atomic_json
from graphbind.indexed_graph import IndexedGraphFormat, indexed_graph_json
from graphbind.json_grammar import JSONGrammar
from graphbind.latent_graph_lm import GraphSampleError
from graphbind.relational_autoencoder import relational_schema
from graphbind.relational_data import reset_vocabulary
from graphbind.relational_evaluation import feature_for
from graphbind.relational_generation_audit import prime_json_prefix
from graphbind.schema import SceneGraph
from graphbind.symbolic_audit import symbolic_alignment

DESTINATION = OUTPUT/'closed_natural_references'


def finite_reference_schema(schema, count):
    bounded = fixed_count_schema(schema,count)
    edge_row = bounded['properties']['e']['items']
    variants = edge_row['items']['anyOf']
    if variants[0]!={'type':'integer'}:
        raise ValueError('Expected the indexed integer-or-predicate tuple grammar')
    variants[0]['enum'] = list(range(count))
    # A finite number can be popped before its comma, unlike the unrestricted number parser.
    # The library then counts that item twice. The final indexed validator checks exact arity.
    edge_row.pop('minItems')
    edge_row.pop('maxItems')
    return bounded


def inventory_prefill(tokenizer, graph):
    wire = indexed_graph_json(graph)
    limit = wire.rindex(',"e":')+len(',"e"')
    tokenized = tokenizer(wire,add_special_tokens=False,return_offsets_mapping=True)
    size = sum(end<=limit for _,end in tokenized['offset_mapping'])
    prefix = torch.tensor(tokenized['input_ids'][:size],dtype=torch.long)
    text = tokenizer.decode(prefix.tolist())
    if not text or not wire.startswith(text) or ',"e":[' in text or len(prefix)>=TOKEN_BUDGET:
        raise ValueError('Supplied prefix must finish before any edge or edge array token')
    return prefix,text


def prepare():
    DESTINATION.mkdir(parents=True,exist_ok=True)
    if (DESTINATION/'native_reference_grammar.json').exists():
        raise FileExistsError('Retain the previous native reference proof')
    settings = json.loads(SETTINGS.read_text())
    tokenizer = AutoTokenizer.from_pretrained(settings['local_model_path'],local_files_only=True)
    eos = tokenizer.eos_token_id
    format = IndexedGraphFormat(relational_schema(reset_vocabulary(settings)))
    grammar = JSONGrammar(tokenizer,[eos])
    rows = json.loads((COUNTS/'protocol.json').read_text())['rows']
    proof = []
    for row in rows:
        graph = SceneGraph.model_validate(row['graph']).symbols_only()
        count = len(graph.nodes)
        schema = finite_reference_schema(format.schema,count)
        allowed = grammar.prefix_function(schema)
        good = indexed_graph_json(graph)
        wire = json.loads(good)
        tokenized = tokenizer.encode(good,add_special_tokens=False)
        prefix,text = inventory_prefill(tokenizer,graph)
        if prefix.tolist()!=tokenized[:len(prefix)]:
            raise ValueError('Inventory prefill differs from native token boundary')
        prime_json_prefix(allowed,torch.tensor([eos]),torch.tensor([*tokenized,eos]))
        predicate = wire['e'][0][1] if wire['e'] else sorted(format.predicates)[0]
        wire['e'] = [[0,predicate,count]]
        invalid = tokenizer.encode(json.dumps(wire,separators=(',',':')),add_special_tokens=False)
        sequence = [eos]
        for token in [*invalid,eos]:
            if token not in allowed(0,torch.tensor(sequence)):
                break
            sequence.append(token)
        else:
            raise ValueError(f'Native indexed grammar allowed a reference outside the inventory for {row["id"]}')
        proof.append({'id':row['id'],'count':count,'supplied_prefix_tokens':len(prefix),
                      'supplied_prefix':text,'supplied_edges':0,'valid_native_graph':'accepted',
                      'one_past_end_reference':'rejected'})
    result = {'status':'passed','library_version':version('lm-format-enforcer'),'records':proof,
              'tuple_arity_check':'post-generation IndexedGraphFormat validation because the numeric enum parser counts nested positions inconsistently'}
    atomic_json(DESTINATION/'native_reference_grammar.json',result)
    return result


def supplied_edge_rollout(model, record, graph, schema, report):
    controller = model.controller
    tokenizer = controller.processor.tokenizer
    prefix,_ = inventory_prefill(tokenizer,graph)
    native = model.parser_latents(record,ARM)
    inputs = {name:value.to(controller.device) for name,value in native.tensors.items()}
    prompt = inputs['input_ids'][0].cpu()
    eos = model.base.generation_config.eos_token_id
    eos = [eos] if isinstance(eos,int) else eos
    if controller.grammar is None:
        controller.grammar = JSONGrammar(tokenizer,eos)
    mask = prime_json_prefix(controller.grammar.prefix_function(schema),prompt,prefix)
    moved = prefix.to(controller.device)[None]
    inputs['input_ids'] = torch.cat((inputs['input_ids'],moved),dim=-1)
    inputs['attention_mask'] = torch.cat((inputs['attention_mask'],torch.ones_like(moved)),dim=-1)
    if 'mm_token_type_ids' in inputs:
        inputs['mm_token_type_ids'] = torch.cat((inputs['mm_token_type_ids'],torch.zeros_like(moved)),dim=-1)

    class Observe(StoppingCriteria):
        def __call__(self,input_ids,scores,**kwargs):
            count = input_ids.shape[-1]-len(prompt)-len(prefix)
            if count%128==0:
                retained = input_ids[0,len(prompt):].detach().cpu()
                raw = tokenizer.decode(retained,skip_special_tokens=True)
                controller.last_generation = {'text':raw,'tokens':retained}
                report(count,raw)
            return torch.zeros(input_ids.shape[0],device=input_ids.device,dtype=torch.bool)

    controller.last_generation = {'text':tokenizer.decode(prefix.tolist()),'tokens':prefix}
    with model.adapter(f'{ARM}_parser'),controller.cached_vision(native):
        output = model.base.generate(**inputs,pixel_values=torch.zeros(1,device=controller.device),do_sample=False,
            use_cache=True,max_new_tokens=TOKEN_BUDGET-len(prefix),prefix_allowed_tokens_fn=mask,
            stopping_criteria=StoppingCriteriaList([Observe()]))
    tokens = output[0,len(prompt):].cpu()
    raw = tokenizer.decode(tokens,skip_special_tokens=True)
    controller.last_generation = {'text':raw,'tokens':tokens}
    if int(output[0,-1]) not in eos:
        raise GraphSampleError('Unfinished supplied-inventory graph at the same full token allowance')
    expected = json.loads(indexed_graph_json(graph))['n']
    if json.loads(raw)['n']!=expected:
        raise GraphSampleError('The continuation did not preserve the whole supplied inventory')
    return model.indexed_format.parse(raw),len(tokens)-len(prefix)


@torch.inference_mode()
def run():
    if (DESTINATION/'result.json').exists():
        raise FileExistsError('Retain the previous reference intervention')
    proof = json.loads((DESTINATION/'native_reference_grammar.json').read_text())
    if proof['status']!='passed' or proof['library_version']!=version('lm-format-enforcer'):
        raise ValueError('Finite-reference native grammar proof must pass')
    prior = json.loads((COUNTS/'result.json').read_text())
    rows = json.loads((COUNTS/'protocol.json').read_text())['rows']
    predicted = json.loads((COUNTS/'count_readout.json').read_text())['predicted_counts']
    review = json.loads((OUTPUT/'reviewed_natural_roles'/'decisions.json').read_text())['reviews']['psg']
    previous = {r['id']:r for r in prior['records']}
    model,checkpoint,stage = load_indexed_checkpoint(DESTINATION)
    controller = model.controller
    unbounded = model.schema
    records = []
    for row in rows:
        key = row['id']
        annotated = SceneGraph.model_validate(row['graph']).symbols_only()
        target = feature_for(row,SOURCE,model.contract)
        variants = dict(previous[key]['arms'])
        for arm,count in (('closed_image_count',predicted[key]),('closed_supplied_inventory',len(annotated.nodes))):
            schema = finite_reference_schema(unbounded,count)
            def progress(tokens,raw):
                atomic_json(DESTINATION/'state.json',{'stage':'rollout','completed_images':len(records),
                    'total':len(rows),'case':key,'arm':arm,'new_tokens':tokens,'prefix':raw})
            try:
                if arm=='closed_image_count':
                    model.schema = schema
                    controller.progress_callback = lambda value:progress(value['generated_tokens'],controller.last_generation.get('text'))
                    graph,trace = model.generate_graph(target,ARM,False,token_budget=TOKEN_BUDGET)
                    new_tokens = len(trace.tokens)
                else:
                    graph,new_tokens = supplied_edge_rollout(model,target,annotated,schema,progress)
                if len(graph.nodes)!=count:
                    raise GraphSampleError('Generated inventory does not match its declared size')
                audit = symbolic_alignment(graph,annotated)
                item = {'status':'valid_complete_graph','prediction':graph.model_dump(),'symbolic_audit':audit,
                        'new_tokens':new_tokens}
                if key in review and review[key]['decision']=='accepted':
                    item['reviewed_binding'] = role_evidence(graph,annotated,review[key])
            except (GraphSampleError,ValueError) as error:
                item = {'status':'failed_graph','failure':str(error)}
            item.update(forced_count=count,raw_text=controller.last_generation.get('text'),
                        total_tokens=len(controller.last_generation.get('tokens',[])))
            variants[arm] = item
        records.append({k:v for k,v in previous[key].items() if k!='arms'} | {'arms':variants})
        atomic_json(DESTINATION/'progress.json',{'records':records})
    summaries = {}
    for arm in records[0]['arms']:
        attempts = [r['arms'][arm] for r in records]
        valid = [a for a in attempts if a['status']=='valid_complete_graph']
        summaries[arm] = {'total':len(attempts),'complete':len(valid),
                        'matched_supplied_positive_nodes':sum(x['symbolic_audit']['counts']['matched_label_nodes'] for x in valid),
                        'matched_supplied_positive_edges':sum(x['symbolic_audit']['counts']['matched_edges'] for x in valid),
                        'reviewed_original_supported':sum(x.get('reviewed_binding',{}).get('outcome')=='original_supported' for x in valid)}
    result = {'records':records,'summaries':summaries,'checkpoint':str(checkpoint),'checkpoint_stage':stage,
              'supplied_nodes':sum(r['supplied_nodes'] for r in records),'supplied_edges':sum(r['supplied_edges'] for r in records),
              'scope':'The first arm adds finite references to the existing image-only count intervention. The second supplies '
                      'all source objects as an explicit diagnostic and generates edges with the image. Context and full token '
                      'allowance are shared. No invalid prediction is repaired.'}
    atomic_json(DESTINATION/'result.json',result)
    atomic_json(DESTINATION/'state.json',{'stage':'completed'})
    return result


if __name__ == '__main__':
    print(json.dumps(run()['summaries'],indent=2))
