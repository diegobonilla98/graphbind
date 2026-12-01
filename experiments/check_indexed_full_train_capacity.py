"""Measure indexed serialization and native grammar capacity on the retained TRAIN set."""
import json
import time

import torch
from transformers import AutoTokenizer

from experiments.calibrate_relational_target import OUTPUT, SOURCE
from experiments.train_relational_residual import SETTINGS
from graphbind.graph_canonical import canonical_graph_json
from graphbind.image_data import atomic_json
from graphbind.indexed_graph import IndexedGraphFormat, indexed_graph_json
from graphbind.json_grammar import JSONGrammar
from graphbind.relational_autoencoder import relational_schema
from graphbind.relational_data import reset_vocabulary
from graphbind.schema import SceneGraph

DESTINATION = OUTPUT/'indexed_full_train_capacity'


def percentile(values, q):
    ordered = sorted(values)
    return ordered[min(len(ordered)-1,int(q*(len(ordered)-1)))]


def run() -> dict:
    DESTINATION.mkdir(exist_ok=False)
    started = time.monotonic()
    settings = json.loads(SETTINGS.read_text())
    tokenizer = AutoTokenizer.from_pretrained(settings['local_model_path'],local_files_only=True)
    formatter = IndexedGraphFormat(relational_schema(reset_vocabulary(settings)))
    rows = json.loads((SOURCE/'selection.json').read_text())['splits']['train']
    eos = tokenizer.eos_token_id
    counts, candidates = [], {}
    out_of_vocabulary = []
    for i,row in enumerate(rows,1):
        graph = SceneGraph.model_validate(row['graph']).symbols_only()
        if not graph.nodes:
            continue
        native_wire = canonical_graph_json(graph)
        indexed_wire = indexed_graph_json(graph)
        n_object = len(tokenizer.encode(native_wire,add_special_tokens=False))+1
        n_indexed = len(tokenizer.encode(indexed_wire,add_special_tokens=False))+1
        observed = {'id':row['id'],'object_tokens':n_object,'indexed_tokens':n_indexed,
                    'nodes':len(graph.nodes),'edges':len(graph.edges)}
        counts.append(observed)
        labels = ({n.label for n in graph.nodes}-formatter.labels,
                  {attr for n in graph.nodes for attr in n.attributes}-formatter.attributes,
                  {e.predicate for e in graph.edges}-formatter.predicates)
        if any(labels):
            out_of_vocabulary.append({'id':row['id'],'labels':list(map(sorted,labels))})
        else:
            for metric in ('indexed_tokens','nodes','edges'):
                if metric not in candidates or observed[metric]>candidates[metric][0][metric]:
                    candidates[metric] = (observed,native_wire,indexed_wire)
        if i%1024==0:
            atomic_json(DESTINATION/'state.json',{'stage':'count_tokens','scanned':i,'train_records':len(rows)})
    summary = dict(train_records=len(rows),nonempty_train_records=len(counts),out_of_vocabulary=out_of_vocabulary,
        statistics={metric:{'median':percentile([r[metric] for r in counts],.5),
                            'p95':percentile([r[metric] for r in counts],.95),
                            'maximum':max(r[metric] for r in counts)}
                    for metric in ('nodes','edges','object_tokens','indexed_tokens')},
        scope='Retained v26 TRAIN graphs and Qwen tokenizer. No DEV or FINAL records evaluated. '
              'Empty unannotated graphs are not treated as negative supervision.')
    atomic_json(DESTINATION/'token_lengths.json',summary | {'records':counts})
    grammar = JSONGrammar(tokenizer,[eos])
    proofs = []
    used = set()
    for reason, (info,expected,wire) in candidates.items():
        if info['id'] in used:
            continue
        used.add(info['id'])
        if canonical_graph_json(formatter.parse(wire))!=expected:
            raise ValueError(f"Indexed round trip changed {info['id']}")
        allowed = grammar.prefix_function(formatter.schema)
        prefix = [eos]
        ids = tokenizer.encode(wire,add_special_tokens=False)+[eos]
        for i,token in enumerate(ids):
            if token not in allowed(0,torch.tensor(prefix)):
                atomic_json(DESTINATION/'grammar_failure.json',info | {'at_token':i,'token_id':token})
                raise ValueError(f"Native grammar rejected {info['id']} at token {i}")
            prefix.append(token)
            if i%256==0:
                atomic_json(DESTINATION/'state.json',{'stage':'native_prefix','id':info['id'],'tokens':i,'total':len(ids)})
        proofs.append(info | {'selection_metric':reason,'grammar_accepts_eos':True})
    result = summary | {'native_prefix_proofs':proofs,'seconds':time.monotonic()-started}
    atomic_json(DESTINATION/'result.json',result)
    atomic_json(DESTINATION/'state.json',{'stage':'completed'})
    return result


if __name__=='__main__':
    torch.set_num_threads(3)
    print(json.dumps({k:v for k,v in run().items() if k!='out_of_vocabulary'},indent=2))
