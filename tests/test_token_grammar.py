import json
import torch
from graphbind.json_grammar import JSONGrammar
from graphbind.relational_generation_audit import prime_json_prefix, inventory_prefix_tokens


class CharacterTokenizer:
    all_special_ids = [0]

    def __len__(self):
        return 128

    def encode(self, text):
        return [ord(value) for value in text]

    def decode(self, tokens):
        return ''.join(chr(int(value)) for value in tokens if int(value))

    def __call__(self,text,**kwargs):
        return {'input_ids':self.encode(text),'offset_mapping':[(i,i+1) for i in range(len(text))]}


def test_actual_token_enforcer_retains_arrays_above_twenty():
    tokenizer = CharacterTokenizer()
    grammar = JSONGrammar(tokenizer, [0])
    schema = {'type': 'object', 'properties': {'nodes': {'type': 'array', 'items': {'type': 'integer'}}},
        'required': ['nodes'], 'additionalProperties': False}
    allowed = grammar.prefix_function(schema)
    prefix = [0]
    for token in tokenizer.encode(json.dumps({'nodes': list(range(40))}, separators=(',', ':'))):
        assert token in allowed(0, torch.tensor(prefix)), f'Full token enforcer rejected prefix {tokenizer.decode(prefix)}'
        prefix.append(token)
    assert 0 in allowed(0, torch.tensor(prefix))


def test_supplied_inventory_prefix_is_consumed_before_relation_continuation():
    tokenizer=CharacterTokenizer();grammar=JSONGrammar(tokenizer,[0])
    schema={'type':'object','properties':{'nodes':{'type':'array','items':{'type':'integer'}},
        'edges':{'type':'array','items':{'type':'integer'}}},'required':['nodes','edges'],'additionalProperties':False}
    supplied=tokenizer.encode('{"nodes":[1,2],"edges":[')
    allowed=prime_json_prefix(grammar.prefix_function(schema),torch.tensor([0]),torch.tensor(supplied))
    prefix=[0]+supplied
    for token in tokenizer.encode('3]}'):
        assert token in allowed(0,torch.tensor(prefix))
        prefix.append(token)
    assert 0 in allowed(0,torch.tensor(prefix))


def test_inventory_prefix_stops_before_edge_array_without_relationship_facts():
    text='{"nodes":[{"id":"n0","label":"cow","attributes":[]}],"edges":[]}'
    ids,prefix=inventory_prefix_tokens(CharacterTokenizer(),text)
    assert prefix.endswith('"edges') and '"source"' not in prefix and '"predicate"' not in prefix
    assert prefix==CharacterTokenizer().decode(ids.tolist())
