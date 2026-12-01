from pathlib import Path
import json
import time
import torch
from transformers import AutoTokenizer
from graphbind.graph_canonical import canonical_graph_json
from graphbind.image_data import atomic_json
from graphbind.json_grammar import JSONGrammar, MAX_JSON_ARRAY_ITEMS
from graphbind.relational_autoencoder import relational_schema
from graphbind.schema import Edge, Node, SceneGraph


CONFIG = Path(__file__).resolve().parents[1]/'configs/relational_reset.json'


def check(settings: dict) -> dict:
    started = time.monotonic()
    tokenizer = AutoTokenizer.from_pretrained(settings['local_model_path'], local_files_only=True)
    graph = SceneGraph(nodes=[Node(id=f'n{i}', label='object', attributes=['visible']) for i in range(32)],
        edges=[Edge(source=f'n{i}', target=f'n{i+1}', predicate='next to') for i in range(31)])
    text = canonical_graph_json(graph)
    eos = tokenizer.eos_token_id
    grammar = JSONGrammar(tokenizer, [eos])
    allowed = grammar.prefix_function(relational_schema({'objects': ['object'],
        'attributes': ['visible'], 'predicates': ['next to']}))
    prefix = [eos]
    tokens = tokenizer.encode(text, add_special_tokens=False)
    for offset, token in enumerate(tokens):
        if token not in allowed(0, torch.tensor(prefix)):
            raise ValueError(f'Native token grammar rejected token {offset}; no graph accepted')
        prefix.append(token)
    if eos not in allowed(0, torch.tensor(prefix)):
        raise ValueError('Complete native-token graph cannot terminate')
    result = {'status': 'passed', 'native_qwen_tokenizer': True, 'gpu_used': False,
        'nodes': 32, 'edges': 31, 'tokens': len(tokens), 'array_guard': MAX_JSON_ARRAY_ITEMS,
        'policy': 'tokenizer_alphabet_preserved_array_override_v2', 'seconds': time.monotonic()-started,
        'scope': 'Actual JSONGrammar -> TokenEnforcer -> native Qwen token prefix path including EOS. Supplied long graph, not learned generation or fidelity.'}
    atomic_json(Path(settings['output_dir'])/'native_token_grammar.json', result)
    return result


if __name__ == '__main__':
    print(json.dumps(check(json.loads(CONFIG.read_text())), indent=2))
