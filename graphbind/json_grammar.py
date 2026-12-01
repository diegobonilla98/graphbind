from collections.abc import Callable
from dataclasses import replace
import torch


RELATION_SCOPE = ('left of', 'right of', 'above', 'below', 'inside', 'next to', 'on', 'holding', 'wearing', 'part of')
MAX_JSON_ARRAY_ITEMS = 2_147_483_647


def graph_parser_config():
    from lmformatenforcer import CharacterLevelParserConfig
    return CharacterLevelParserConfig(max_json_array_length=MAX_JSON_ARRAY_ITEMS)


def edge_schema(identities: list[str] | None = None) -> dict:
    reference = {'type': 'string', 'enum': identities} if identities is not None else {'type': 'string', 'pattern': 'n[0-9]+'}
    return {'type': 'object', 'properties': {'source': reference, 'predicate': {'type': 'string', 'enum': list(RELATION_SCOPE)},
        'target': reference}, 'required': ['source', 'predicate', 'target'], 'additionalProperties': False}


def graph_schema(inventory_only: bool = False) -> dict:
    node = {'type': 'object', 'properties': {'id': {'type': 'string', 'pattern': 'n[0-9]+'},
        'label': {'type': 'string', 'minLength': 1, 'maxLength': 96},
        'attributes': {'type': 'array', 'items': {'type': 'string'}}},
        'required': ['id', 'label', 'attributes'], 'additionalProperties': False}
    edges = {'type': 'array', 'items': edge_schema()}
    if inventory_only:
        return {'type': 'object', 'properties': {'nodes': {'type': 'array', 'minItems': 1, 'items': node}},
            'required': ['nodes'], 'additionalProperties': False}
    return {'type': 'object', 'properties': {'nodes': {'type': 'array', 'minItems': 1, 'items': node}, 'edges': edges},
        'required': ['nodes', 'edges'], 'additionalProperties': False}


class JSONGrammar:
    def __init__(self, tokenizer, eos_ids: list[int]):
        from lmformatenforcer.tokenenforcer import TokenEnforcerTokenizerData
        zero = tokenizer.encode('0')[-1]
        special = set(tokenizer.all_special_ids)
        regular = []
        for token_id in range(len(tokenizer)):
            if token_id not in special:
                after = tokenizer.decode([zero, token_id])[1:]
                single = tokenizer.decode([token_id])
                regular.append((token_id, after, len(after) > len(single)))
        self.data = TokenEnforcerTokenizerData(regular,
            lambda ids: tokenizer.decode(ids).rstrip('\ufffd'), eos_ids, False, len(tokenizer))

    def prefix_function(self, schema: dict) -> Callable:
        from lmformatenforcer import JsonSchemaParser
        from lmformatenforcer.tokenenforcer import TokenEnforcer
        enforcer = TokenEnforcer(self.data, JsonSchemaParser(schema, config=graph_parser_config()))
        enforcer.root_parser.config = replace(enforcer.root_parser.config,
            max_json_array_length=MAX_JSON_ARRAY_ITEMS)
        def allowed(batch_id: int, tokens: torch.Tensor) -> list[int]:
            return enforcer.get_allowed_tokens(tokens.tolist()).allowed_tokens
        return allowed
