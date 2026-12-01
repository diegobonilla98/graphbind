"""Test a graph-only residual whose role labels share pretrained lexical information."""
from collections import defaultdict
import json
from pathlib import Path
import time

from safetensors import safe_open
import torch
from torch.nn.functional import normalize
from transformers import AutoTokenizer

from experiments.prepare_scoped_role_readout import DESTINATION, LOCATION, ROLES
from experiments.probe_scoped_role_readout import normalized_targets, scoped_kernels
from experiments.probe_scoped_role_residual import compare
from experiments.train_relational_residual import SETTINGS
from graphbind.image_data import atomic_json
from graphbind.schema import SceneGraph

EMBEDDING_PARAMETER = 'model.language_model.embed_tokens.weight'


def frozen_lexical_vectors(model_dir: Path, symbols: set[str]) -> dict[str,torch.Tensor]:
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir),local_files_only=True)
    shards = json.loads((model_dir/'model.safetensors.index.json').read_text())['weight_map']
    tokens = {symbol:tokenizer.encode(' '+symbol,add_special_tokens=False) for symbol in sorted(symbols)}
    token_ids = sorted({index for values in tokens.values() for index in values})
    with safe_open(str(model_dir/shards[EMBEDDING_PARAMETER]),framework='pt',device='cpu') as shard:
        embeddings = shard.get_slice(EMBEDDING_PARAMETER)
        selected = {index:embeddings[index:index+1].float().squeeze(0) for index in token_ids}
    return {symbol:normalize(torch.stack([selected[index] for index in ids]).mean(0),dim=0)
            for symbol,ids in tokens.items() if ids}


def semantic_role_kernel(graphs: list[SceneGraph], model_dir: Path) -> torch.Tensor:
    """Compare directed fact bindings by a product of fixed lexical and location kernels."""
    parts = defaultdict(list)
    symbols = set()
    for i,graph in enumerate(graphs):
        graph = graph.symbols_only()
        nodes = {n.id:n for n in graph.nodes}
        loc = {edge.source:nodes[edge.target].label for edge in graph.edges if edge.predicate==LOCATION}
        for edge in graph.edges:
            if edge.predicate not in ROLES:
                continue
            pair = [nodes[edge.source],nodes[edge.target]]
            entry = [(node.label,tuple(node.attributes),loc.get(node.id,'')) for node in pair]
            parts[edge.predicate].append((i,*entry))
            for label,attrs,_ in entry:
                symbols.add(label)
                symbols.update(attrs)
    result = torch.zeros((len(graphs),len(graphs)),dtype=torch.float64)
    if not parts:
        return result
    vectors = frozen_lexical_vectors(model_dir,symbols)
    empty = torch.zeros_like(next(iter(vectors.values())))
    for rows in parts.values():
        group_counts = torch.bincount(torch.tensor([row[0] for row in rows]),minlength=len(graphs))
        groups = torch.zeros((len(graphs),len(rows)),dtype=torch.float64)
        for j,(i,*_) in enumerate(rows):
            groups[i,j] = 1./group_counts[i]
        similarity = None
        for endpoints in (1,2):
            labels, properties, positions = zip(*(row[endpoints] for row in rows))
            label_index = {term:i for i,term in enumerate(sorted(set(labels)))}
            position_index = {term:i for i,term in enumerate(sorted(set(positions)))}
            label_ids = torch.tensor([label_index[name] for name in labels])
            position_ids = torch.tensor([position_index[name] for name in positions])
            lexical = torch.stack([vectors[name] for name in labels])
            attributes = torch.stack([normalize(torch.stack([vectors[a] for a in attrs]).mean(0),dim=0)
                                      if attrs else empty for attrs in properties])
            endpoint_kernel = (.5*(label_ids[:,None]==label_ids) + .4*(lexical@lexical.T)
                               + .1*(attributes@attributes.T)).double()
            endpoint_kernel *= .4 + .6*(position_ids[:,None]==position_ids)
            similarity = endpoint_kernel if similarity is None else similarity*endpoint_kernel
        result += groups @ similarity @ groups.T
    return result


def run() -> dict:
    output = DESTINATION/'semantic_residual_result.json'
    if output.exists():
        raise FileExistsError(f'Retain the completed diagnostic at {output}')
    started = time.monotonic()
    protocol = json.loads((DESTINATION/'protocol.json').read_text())
    split = protocol['splits']
    review = json.loads((DESTINATION/'visual_decisions.json').read_text())['reviews']
    candidate = {r['id']:r for r in json.loads((DESTINATION/'review_candidates.json').read_text())}
    roles = [r for r in split['review'] if review[r['id']]['decision']=='accepted']
    rows = split['train']+split['transfer']+roles
    foils = [candidate[r['id']] for r in roles]
    train_count = len(split['train'])
    graphs = [SceneGraph.model_validate(r['graph']) for r in rows]
    wrong = [SceneGraph.model_validate(r['wrong_graph']) for r in foils]
    kernels = scoped_kernels(graphs,wrong,train_count)
    model_dir = Path(json.loads(SETTINGS.read_text())['local_model_path'])
    semantic = semantic_role_kernel(graphs+wrong,model_dir)
    kernels['interaction'] = kernels['location'] + semantic
    queries = range(len(rows)-len(foils),len(rows))
    separations = [float((semantic[i,:train_count]-semantic[len(rows)+j,:train_count]).abs().max())
                   for j,i in enumerate(queries)]
    targets, contract = normalized_targets(rows,train_count)
    result = {'targets':{key:compare(target,rows,foils,kernels,train_count,len(split['transfer']))
                         for key,target in targets.items()},'contract':contract,'seconds':time.monotonic()-started,
              'role_kernel_separation_on_train':separations,
              'scope':'Exploratory replay with a symbols-only fixed lexical kernel. Per-predicate similarities multiply distinct '
                      'source and target terms that use categorical location and fixed Qwen input embeddings. '
                      'The separate location-only residual and training-only selection are unchanged.'}
    atomic_json(output,result)
    return result


if __name__ == '__main__':
    torch.set_num_threads(5)
    result = run()
    print(json.dumps({target:{scope:{key:view.get(key) for key in (
        'fve','residual_amplitude','vs_location_residual','role_accuracy')}
        for scope,view in values['scopes'].items()} for target,values in result['targets'].items()},indent=2))
