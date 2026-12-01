from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from .graph_canonical import canonical_graph_json
from .indexed_graph import INDEXED_GRAPH_PROMPT, IndexedGraphFormat, indexed_graph_json
from .json_grammar import JSONGrammar,MAX_JSON_ARRAY_ITEMS
from .latent_graph_lm import GraphSampleError, LatentGraphLM, VisualLatents, parse_graph_json, strip_json_fence
from .latent_graph_policy import GraphPolicyTrace
from .relational_adapters import active_adapter, attach_adapter_banks, bank_parameters, copy_adapter
from .relational_features import NativeFeatureContract, NativeFeatureRecord, configure_reset_prompt
from .schema import SceneGraph


ARMS = ('pooled', 'spatial')
BANKS = tuple(f'{arm}_{purpose}' for arm in ARMS for purpose in ('parser', 'reference', 'graph', 'bag'))


def contracts_equal(first: dict, second: dict) -> bool:
    return json.dumps(first,sort_keys=True)==json.dumps(second,sort_keys=True)


def relational_schema(vocabulary: dict) -> dict:
    labels = sorted({value for value in vocabulary['objects'] if not value.startswith('<')} | {'unknow'})
    attributes = sorted(value for value in vocabulary['attributes'] if not value.startswith('<'))
    predicates = sorted(value for value in vocabulary['predicates'] if not value.startswith('<'))
    reference = {'type': 'string', 'pattern': 'n[0-9]+'}
    node = {'type': 'object', 'properties': {'id': reference, 'label': {'type': 'string', 'enum': labels},
        'attributes': {'type': 'array', 'items': {'type': 'string', 'enum': attributes}}},
        'required': ['id', 'label', 'attributes'], 'additionalProperties': False}
    edge = {'type': 'object', 'properties': {'source': reference, 'predicate': {'type': 'string', 'enum': predicates},
        'target': reference}, 'required': ['source', 'predicate', 'target'], 'additionalProperties': False}
    return {'type': 'object', 'properties': {'nodes': {'type': 'array', 'items': node},
        'edges': {'type': 'array', 'items': edge}}, 'required': ['nodes', 'edges'], 'additionalProperties': False}


class GraphFeatureReadout(nn.Module):
    def __init__(self, hidden_size: int, contract: NativeFeatureContract, arm: str):
        super().__init__()
        count = 1 if arm == 'pooled' else contract.tokens
        self.queries = nn.Parameter(torch.randn(count, hidden_size) * .02)
        self.norm = nn.LayerNorm(hidden_size)
        self.projection = nn.Linear(hidden_size, len(contract.levels) * contract.channels)
        nn.init.normal_(self.projection.weight, std=1e-4)
        nn.init.zeros_(self.projection.bias)
        self.levels, self.channels = len(contract.levels), contract.channels

    def forward(self, hidden: Tensor) -> Tensor:
        output = self.projection(self.norm(hidden.float()))
        return output.reshape(-1, self.levels, self.channels).permute(1, 0, 2)


class RelationalFeatureAutoencoder(nn.Module):
    """Pretrained parser/reconstructor, with complete discrete graphs as the only bridge."""
    def __init__(self, controller: LatentGraphLM, vocabulary: dict, contract: NativeFeatureContract,
                 rank: int = 8, context_limit: int = 32768):
        super().__init__()
        configure_reset_prompt(controller)
        self.controller, self.contract, self.context_limit = controller, contract, context_limit
        if contract.model_id != controller.model_id or contract.revision != controller.revision:
            raise ValueError('Autoencoder must reconstruct the exact native input checkpoint')
        self.base = controller.model
        self.vocabulary = vocabulary
        self.vocabulary_checksum = hashlib.sha256(json.dumps(vocabulary, sort_keys=True).encode()).hexdigest()
        self.schema = relational_schema(vocabulary)
        self.indexed_format: IndexedGraphFormat | None = None
        count = attach_adapter_banks(self.base.model.language_model, BANKS, rank)
        if not count:
            raise RuntimeError('No native Qwen language attention projections matched adapter banks')
        self.readouts = nn.ModuleDict({f'{arm}_{scope}': GraphFeatureReadout(
            self.base.config.text_config.hidden_size, contract, arm) for arm in ARMS for scope in ('graph', 'bag')})
        self.readouts.to(controller.device)
        for arm in ARMS:
            self.readouts[f'{arm}_bag'].load_state_dict(self.readouts[f'{arm}_graph'].state_dict())
            copy_adapter(self.base,f'{arm}_graph',f'{arm}_bag')
        copy_adapter(self.base,'pooled_parser','spatial_parser')
        for arm in ARMS:
            for parameter in bank_parameters(self.base, f'{arm}_reference'):
                parameter.requires_grad_(False)
        for arm in ARMS:
            shape = (len(contract.levels), 1 if arm == 'pooled' else contract.tokens, contract.channels)
            self.register_buffer(f'{arm}_mean', torch.zeros(shape, device=controller.device))
            self.register_buffer(f'{arm}_variance', torch.ones(len(contract.levels), 1, 1, device=controller.device))
        self.base.eval()
        self.checkpointing = False

    def use_indexed_parser(self) -> None:
        self.indexed_format = IndexedGraphFormat(relational_schema(self.vocabulary))
        self.schema = self.indexed_format.schema

    def parser_latents(self, record: NativeFeatureRecord, arm: str) -> VisualLatents:
        latents = record.parser_latents(arm)
        if self.indexed_format is None:
            return latents
        return self.controller.retask(latents, INDEXED_GRAPH_PROMPT)

    def enable_checkpointing(self) -> None:
        self.base.model.language_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={'use_reentrant': False})
        self.base.model.language_model.train()
        self.checkpointing = True

    def adapter(self, name: str | None):
        return active_adapter(self.base, name)

    def parameters_for(self, arm: str, purpose: str) -> list[nn.Parameter]:
        name = f'{arm}_{purpose}'
        values = bank_parameters(self.base, name)
        return values if purpose == 'parser' else values + list(self.readouts[name].parameters())

    @torch.no_grad()
    def snapshot_reference(self, arm: str) -> None:
        copy_adapter(self.base, f'{arm}_parser', f'{arm}_reference')

    @torch.no_grad()
    def set_statistics(self, arm: str, mean: Tensor, variance: Tensor) -> None:
        if tuple(mean.shape) != tuple(getattr(self, f'{arm}_mean').shape):
            raise ValueError('Training-only feature mean differs from native target contract')
        if variance.shape != (len(self.contract.levels), 1, 1) or (variance <= 0).any():
            raise ValueError('Feature-level target variances must be finite and positive')
        getattr(self, f'{arm}_mean').copy_(mean)
        getattr(self, f'{arm}_variance').copy_(variance)
        for scope in ('graph', 'bag'):
            self.readouts[f'{arm}_{scope}'].projection.bias.copy_(mean.mean(1).flatten())

    def normalized_mse(self, prediction: Tensor, target: Tensor, arm: str) -> Tensor:
        if prediction.shape != target.shape:
            raise ValueError('Reconstruction must have exactly the same shape as encoder input features')
        return ((prediction.float() - target.float()).square() / getattr(self, f'{arm}_variance')).mean()

    def _graph_inputs(self, graph: SceneGraph, arm: str, scope: str) -> tuple[Tensor, Tensor, int]:
        return self._serialized_graph_inputs(canonical_graph_json(graph, include_edges=scope == 'graph'), arm, scope)

    def _serialized_graph_inputs(self, text: str, arm: str, scope: str) -> tuple[Tensor, Tensor, int]:
        prompt = ('Reconstruct frozen visual features from this complete symbolic scene graph. '
                  'References express connectivity only. Omitted facts are unspecified.\n' + text)
        tokenizer = self.controller.processor.tokenizer
        messages = [{'role': 'user', 'content': prompt}]
        rendered = self.controller.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        ids = tokenizer.encode(rendered, add_special_tokens=False)
        queries = self.readouts[f'{arm}_{scope}'].queries
        if len(ids) + len(queries) > self.context_limit:
            raise GraphSampleError('Complete graph exceeds declared reconstructor context; no graph was truncated')
        token_ids = torch.tensor([ids], device=self.controller.device)
        embedded = self.base.get_input_embeddings()(token_ids)
        values = torch.cat([embedded, queries.to(embedded.dtype)[None]], dim=1)
        return values, torch.ones(values.shape[:2], dtype=torch.long, device=values.device), len(queries)

    def reconstruct(self, graph: SceneGraph, arm: str, scope: str = 'graph') -> Tensor:
        if arm not in ARMS or scope not in {'graph', 'bag'}:
            raise ValueError('Explicit reconstructor arm/scope must be pooled|spatial and graph|bag')
        values, mask, count = self._graph_inputs(graph, arm, scope)
        with self.adapter(f'{arm}_{scope}'):
            hidden = self.base.model.language_model(inputs_embeds=values, attention_mask=mask,
                past_key_values=None, use_cache=False, return_dict=True).last_hidden_state[0, -count:]
            mean=getattr(self,f'{arm}_mean')
            return self.readouts[f'{arm}_{scope}'](hidden)+mean-mean.mean(1,keepdim=True)

    def _teacher_hidden(self, record: NativeFeatureRecord, arm: str, tokens: Tensor,
                        latents: VisualLatents | None = None) -> Tensor:
        latents = self.parser_latents(record, arm) if latents is None else latents
        tensors = {k:v.to(self.controller.device).clone() for k,v in latents.tensors.items()}
        prefix = tensors['input_ids'].shape[-1]
        suffix = tokens.to(self.controller.device)[None]
        tensors['input_ids'] = torch.cat([tensors['input_ids'], suffix], -1)
        tensors['attention_mask'] = torch.cat([tensors['attention_mask'], torch.ones_like(suffix)], -1)
        if 'mm_token_type_ids' in tensors:
            tensors['mm_token_type_ids'] = torch.cat([tensors['mm_token_type_ids'], torch.zeros_like(suffix)], -1)
        if tensors['input_ids'].shape[-1] > self.context_limit:
            raise GraphSampleError('Complete parser teacher sequence exceeds context; no graph was truncated')
        with self.controller.cached_vision(latents):
            output = self.base.model(**tensors, pixel_values=torch.zeros(1, device=self.controller.device),
                                     past_key_values=None, use_cache=False, return_dict=True)
        return output.last_hidden_state[0, prefix - 1:prefix + len(tokens) - 1]

    def supervised_parser_loss(self, record: NativeFeatureRecord, graph: SceneGraph, arm: str) -> Tensor:
        tokenizer = self.controller.processor.tokenizer
        eos = self.base.generation_config.eos_token_id
        eos = eos if isinstance(eos, int) else eos[0]
        wire = indexed_graph_json(graph) if self.indexed_format is not None else canonical_graph_json(graph)
        tokens = torch.tensor(tokenizer.encode(wire, add_special_tokens=False) + [eos])
        with self.adapter(f'{arm}_parser'):
            hidden = self._teacher_hidden(record, arm, tokens)
            loss = hidden.new_zeros((), dtype=torch.float32)
            for start in range(0, len(tokens), 32):
                logits = self.base.lm_head(hidden[start:start + 32]).float()
                loss = loss + F.cross_entropy(logits, tokens[start:start + 32].to(logits.device), reduction='sum')
            return loss / len(tokens)

    def generate_graph(self, record: NativeFeatureRecord, arm: str, sample: bool = False,
                       temperature: float = .7, token_budget: int = 8192) -> tuple[SceneGraph, GraphPolicyTrace]:
        latents = self.parser_latents(record, arm)
        was_training=self.base.model.language_model.training
        self.base.model.language_model.eval()
        try:
            with self.adapter(f'{arm}_parser'):
                text, tokens = self.controller.generate_text(latents, sample=sample, temperature=temperature,
                    token_budget=token_budget, chunk_tokens=token_budget, output_schema=self.schema)
        finally:
            self.base.model.language_model.train(was_training)
        if self.indexed_format is not None:
            graph = self.indexed_format.parse(text)
        else:
            raw = json.loads(strip_json_fence(text))
            graph = SceneGraph(nodes=[]) if raw == {'nodes': [], 'edges': []} else parse_graph_json(text)
        return graph, GraphPolicyTrace(latents, tokens, self.schema, temperature, sample)

    def policy_log_probs(self, record: NativeFeatureRecord, arm: str, trace: GraphPolicyTrace,
                         reference: bool = False) -> Tensor:
        if not trace.sampled:
            raise ValueError('Policy likelihood requires an actual independent stochastic trajectory')
        expected=record.parser_latents(arm)
        if len(trace.latents.deepstack)!=len(expected.deepstack) or trace.latents.image_hash!=record.image_sha256 or any(not torch.equal(a,b) for a,b in
            zip([trace.latents.pooled,*trace.latents.deepstack],[expected.pooled,*expected.deepstack])):
            raise ValueError('Policy trajectory image features differ from the input/target record')
        if self.indexed_format is not None:
            indexed = self.parser_latents(record, arm)
            if (trace.schema != self.schema or trace.latents.prompt_hash != indexed.prompt_hash
                    or not all(torch.equal(trace.latents.tensors.get(key, torch.empty(0)), value)
                               for key, value in indexed.tensors.items())):
                raise ValueError('Policy trajectory differs from the indexed graph prompt or grammar')
        tokenizer = self.controller.processor.tokenizer
        if self.controller.grammar is None:
            eos = self.base.generation_config.eos_token_id
            self.controller.grammar = JSONGrammar(tokenizer, [eos] if isinstance(eos, int) else eos)
        allowed = self.controller.grammar.prefix_function(trace.schema) if trace.schema else None
        ids = trace.latents.tensors['input_ids'][0].tolist()
        choices: list[list[int] | None] = []
        for token in trace.tokens.tolist():
            valid = sorted(allowed(0, torch.tensor(ids))) if allowed else None
            if valid is not None and token not in valid:
                raise ValueError('Sampled token is outside its exact generation grammar')
            choices.append(valid)
            ids.append(token)
        with torch.set_grad_enabled(torch.is_grad_enabled() and not reference), self.adapter(f'{arm}_{"reference" if reference else "parser"}'):
            hidden = self._teacher_hidden(record, arm, trace.tokens, trace.latents)
            result = []
            for start in range(0, len(trace.tokens), 16):
                logits = self.base.lm_head(hidden[start:start + 16]).float() / trace.temperature
                for offset, row in enumerate(logits):
                    index = start + offset
                    valid = choices[index]
                    token = int(trace.tokens[index])
                    if valid is not None:
                        row = row[torch.tensor(valid, device=row.device)]
                        token = valid.index(token)
                    result.append(row[token] - row.logsumexp(0))
            return torch.stack(result)

    def learned_state(self) -> dict[str, Tensor]:
        return {name: value.detach().cpu().clone() for name,value in self.state_dict().items()
                if name.startswith('readouts.') or '.a.' in name or '.b.' in name
                or name in {f'{arm}_{kind}' for arm in ARMS for kind in ('mean', 'variance')}}

    def load_learned_state(self, state: dict[str, Tensor]) -> None:
        expected = self.learned_state()
        if set(state) != set(expected) or any(state[k].shape != expected[k].shape for k in expected):
            raise ValueError('Relational checkpoint adapter/readout architecture differs')
        self.load_state_dict(state, strict=False)

    def checkpoint_identity(self) -> dict:
        identity = {'format': 'strict_relational_native_autoencoder_v1', 'contract': asdict(self.contract),
            'contract_checksum': self.contract.fingerprint(), 'vocabulary_checksum': self.vocabulary_checksum,
            'symbol_schema_checksum':hashlib.sha256(json.dumps(self.schema,sort_keys=True).encode()).hexdigest(),
            'grammar_array_guard':MAX_JSON_ARRAY_ITEMS,
            'grammar_token_enforcer_policy':'tokenizer_alphabet_preserved_array_override_v2',
            'pooled_reduction': 'mean_in_native_feature_dtype',
            'context_limit': self.context_limit, 'frozen_pretrained_parameters_included': False}
        if self.indexed_format is not None:
            identity['parser_format'] = 'indexed_graph_v1'
            identity['parser_prompt_checksum'] = hashlib.sha256(INDEXED_GRAPH_PROMPT.encode()).hexdigest()
        return identity


def save_reset_checkpoint(path: Path, model: RelationalFeatureAutoencoder, stage: dict,
                          optimizers: dict[str, torch.optim.Optimizer] | None = None) -> None:
    payload = {**model.checkpoint_identity(), 'learned': model.learned_state(), 'stage': stage,
        'optimizers': {k:v.state_dict() for k,v in (optimizers or {}).items()},
        'cpu_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}
    temporary = path.with_suffix('.tmp')
    torch.save(payload, temporary)
    temporary.replace(path)


def load_reset_checkpoint(path: Path, model: RelationalFeatureAutoencoder,
                          optimizers: dict[str, torch.optim.Optimizer] | None = None,
                          restore_rng: bool = True) -> dict:
    payload = torch.load(path, weights_only=True, map_location='cpu')
    for key,value in model.checkpoint_identity().items():
        if payload.get(key) != value:
            raise ValueError(f'Relational checkpoint {key} differs from current architecture/ontology')
    model.load_learned_state(payload['learned'])
    for key,optimizer in (optimizers or {}).items():
        optimizer.load_state_dict(payload['optimizers'][key])
    if restore_rng:
        torch.set_rng_state(payload['cpu_rng'])
        if payload['cuda_rng']:
            torch.cuda.set_rng_state_all(payload['cuda_rng'])
    return payload['stage']
