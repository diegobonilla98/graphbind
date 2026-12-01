"""Open graph messages and a pretrained, activation-only Qwen transcription path."""
from dataclasses import dataclass
import json
import re

import torch
from torch import nn
from torch.nn import functional as F

from .latent_graph_lm import VisualLatents
from .relational_adapters import active_adapter, attach_adapter_banks, bank_parameters
from .schema import Edge, Node, SceneGraph

GRAPH_PROMPT = """Describe the most visible things in the image as a concise graph. Output only JSON.
Use n for distinct physical entities and e for directed relationships. Each n entry is [noun, [short visible properties]]. Properties can include color, texture, size or a coarse location such as "upper left". Each e entry is [zero-based subject index, relationship, zero-based object index]. Example format only:
{"n":[["cat",["black","left"]],["chair",["wooden"]]],"e":[[0,"under",1]]}
Use ordinary words in English, distinguish individuals, and include important supported interactions, positions or parts. Prefer salient facts. The number of entries may vary. Omit uncertainty, coordinates, numbers in descriptions, repeated facts and commentary. Close the JSON promptly."""
LINE_PROMPT = """Describe the salient visible scene as a short graph. Use only the following line format, then stop.
N | noun | property | property
E | zero-based subject index | relationship | zero-based object index

Example for an unrelated scene:
N | cat | black | left
N | chair | wood
E | 0 | under | 1

Each N line introduces one distinct physical entity. Its index is its position among N lines, starting at zero. The name and each optional property use short ordinary English. After the entities, use E lines for important visible relationships. Each E line must refer to two different listed entities. Mention locations, interactions and parts where useful. Choose the number of lines based on the scene. Avoid repetition, guesses, coordinates and extra text."""
TEXT_PROMPT = """Describe the most visible things in the image in concise ordinary English. Describe distinct entities, visible attributes, coarse locations and the important supported spatial or action relationships between them. Use unambiguous references to individual objects. Prefer salient facts. Omit uncertainty, coordinates and commentary."""

RICH_LINE_PROMPT = """Describe the visible scene as a detailed graph someone could use to distinguish this image from other images of the same kind. Output only the following lines.
N | noun | visible property | visible property
E | zero-based subject index | relationship | zero-based object index

For example:
N | chair | dark wood | foreground left | facing right
N | bag | cream canvas | shoulder strap
N | window | wide | bright | upper background
E | 1 | resting on | 0
E | 0 | left of | 2

Declare all entities first. Use separate entries for visually distinct instances. Describe useful background and surfaces as well as foreground entities when visible. Include color, texture, pose, orientation, coarse location and scale where informative. Describe supported arrangements, parts and interactions after the entities. Reference only declared indices and avoid duplicate or self edges. Use ordinary phrases and omit commentary, numeric coordinates, uncertainty and guesses. Give as much grounded detail as the scene warrants."""

WORD = re.compile(r"[A-Za-z]+(?:[ '-][A-Za-z]+)*")


def parse_message(text: str) -> SceneGraph:
    text = text.strip()
    if text.startswith('```json\n') and text.endswith('```'):
        text = text[len('```json\n'):-3]
    obj = json.loads(text)
    if not isinstance(obj, dict) or set(obj) != {'n', 'e'}:
        raise ValueError('Expected exactly graph fields n and e')
    if not isinstance(obj['n'], list) or not isinstance(obj['e'], list):
        raise ValueError('Expected arrays for n and e')

    def phrase(value):
        if not isinstance(value, str):
            raise ValueError('Expected a textual property, label or predicate')
        value = ' '.join(value.split())
        if len(value) > 72 or not WORD.fullmatch(value):
            raise ValueError('Expected a short English phrase')
        return value.lower()

    nodes = []
    for row in obj['n']:
        if not isinstance(row, list) or len(row) != 2 or not isinstance(row[1], list):
            raise ValueError('Expected [name, properties]')
        nodes.append(Node(id=str(len(nodes)), label=phrase(row[0]), attributes=[phrase(x) for x in row[1]]))
    edges = []
    for row in obj['e']:
        if not isinstance(row, list) or len(row) != 3 or type(row[0]) is not int or type(row[2]) is not int:
            raise ValueError('Expected [integer subject, predicate, integer object]')
        edges.append(Edge(source=str(row[0]), predicate=phrase(row[1]), target=str(row[2])))
    return SceneGraph(nodes=nodes, edges=edges)


def parse_lines(text: str) -> SceneGraph:
    """Accept a completed sequence of open-valued node and edge declarations."""
    nodes, edges = [], []
    for line in text.strip().splitlines():
        if not line.strip():
            continue
        kind, *fields = [field.strip() for field in line.split('|')]
        if kind == 'N' and fields and not edges:
            nodes.append([fields[0], fields[1:]])
        elif (kind == 'E' and len(fields) == 3 and re.fullmatch(r'[0-9]{1,3}', fields[0])
              and re.fullmatch(r'[0-9]{1,3}', fields[2])):
            edges.append([int(fields[0]), fields[1], int(fields[2])])
        else:
            raise ValueError('Expected a node or edge declaration')
    if not nodes:
        raise ValueError('No entity declarations')
    return parse_message(json.dumps({'n': nodes, 'e': edges}))


def compact_graph(graph: SceneGraph) -> str:
    from .graph_canonical import canonical_graph
    graph = canonical_graph(graph)
    ids = {node.id: i for i, node in enumerate(graph.nodes)}
    return json.dumps({'n': [[n.label, n.attributes] for n in graph.nodes],
                       'e': [[ids[e.source], e.predicate, ids[e.target]] for e in graph.edges]},
                      ensure_ascii=False, separators=(',', ':'))


@dataclass
class Attempt:
    tokens: torch.Tensor
    text: str
    graph: SceneGraph | None
    failure: str | None
    log_probability: float | None


class NativeGraphNLA:
    def __init__(self, controller, rank=8, mode='graph', target='final', wire='json', decoder_banks=()):
        self.controller = controller
        self.base = controller.model
        self.device = controller.device
        self.tokenizer = controller.processor.tokenizer
        self.mode = mode
        self.wire = wire
        self.prompt = {'lines':LINE_PROMPT, 'rich_lines':RICH_LINE_PROMPT}.get(wire,GRAPH_PROMPT) if mode == 'graph' else TEXT_PROMPT
        self.target = target
        self.reconstruction_instruction = 'Describe what visual scene is expressed by this message:\n'
        self.eos = tuple(self.base.generation_config.eos_token_id)
        self.pad = self.base.generation_config.pad_token_id
        self.base.eval()
        attach_adapter_banks(self.base.model.language_model, ('student', 'reference', *decoder_banks), rank)
        for parameter in self.parameters('reference'):
            parameter.requires_grad_(False)
        self.vector_cache = {}

    def parameters(self, policy='student'):
        return bank_parameters(self.base, policy)

    def snapshot_reference(self):
        from .relational_adapters import copy_adapter
        copy_adapter(self.base, 'student', 'reference')

    def target_field(self, record):
        if self.target == 'all':
            return record.levels
        field = record.levels[0]
        if self.target == 'final':
            return field
        raise ValueError(f'Unknown frozen reconstruction target {self.target}')

    def latents(self, record, *, warm_teacher=False):
        original = record.latents
        exposed = original.deepstack if self.target == 'all' or warm_teacher else [torch.zeros_like(x) for x in original.deepstack]
        isolated = VisualLatents(original.tensors, original.pooled, exposed, original.revision,
                                 original.image_hash, original.prompt_hash, original.spatial_merge_size)
        return self.controller.retask(isolated, self.prompt)

    def pack(self, latents):
        first = latents[0]
        tensors = {}
        for key, value in first.tensors.items():
            if any(not torch.equal(x.tensors[key], value) for x in latents[1:]):
                raise ValueError('A batch must have identical image-independent prompt and grid')
            tensors[key] = value.expand(len(latents), *value.shape[1:]).contiguous().to(self.device)
        mixed = VisualLatents(tensors, torch.cat([x.pooled for x in latents]),
                              [torch.cat(values) for values in zip(*(x.deepstack for x in latents), strict=True)],
                              first.revision, 'batch', first.prompt_hash, first.spatial_merge_size)
        return mixed, tensors

    @torch.no_grad()
    def sample(self, latents, cap, temperature, policy='student', greedy=False, score=False):
        mixed, tensors = self.pack(latents)
        with active_adapter(self.base, policy), self.controller.cached_vision(mixed):
            output = self.base.generate(**tensors, pixel_values=torch.zeros(1, device=self.device),
                                        max_new_tokens=cap, do_sample=not greedy, use_cache=True,
                                        top_k=0 if not greedy else None, top_p=1. if not greedy else None,
                                        temperature=temperature if not greedy else None, repetition_penalty=1.,
                                        return_dict_in_generate=True, output_scores=score,
                                        eos_token_id=list(self.eos), pad_token_id=self.pad)
        if self.controller.last_vision_cache_calls != 1:
            raise RuntimeError('Expected exactly one frozen image input per generation batch')
        attempts = []
        for i, seq in enumerate(output.sequences[:, tensors['input_ids'].shape[1]:].cpu()):
            stop = next((j + 1 for j, token in enumerate(seq.tolist()) if token in self.eos), None)
            seq = seq[:stop]
            score_value = None
            if score:
                score_value = sum(float(logits[i].float().log_softmax(0)[seq[j]])
                                  for j, logits in enumerate(output.scores[:len(seq)]))
            text = self.tokenizer.decode(seq, skip_special_tokens=True)
            graph, failure = None, None
            if stop is None:
                failure = 'token cap'
            else:
                try:
                    if self.mode == 'graph':
                        graph = parse_lines(text) if self.wire in ('lines','rich_lines') else parse_message(text)
                    if self.mode == 'text' and not text.strip():
                        raise ValueError('Empty description')
                except ValueError as error:
                    failure = str(error)
            attempts.append(Attempt(seq, text, graph, failure, score_value))
        return attempts

    def log_probabilities(self, latents, attempts, temperature, policy):
        mixed, tensors = self.pack(latents)
        prefix = tensors['input_ids'].shape[1]
        suffix = nn.utils.rnn.pad_sequence([x.tokens for x in attempts], batch_first=True,
                                           padding_value=self.pad).to(self.device)
        length = torch.tensor([len(x.tokens) for x in attempts], device=self.device)
        mask = torch.arange(suffix.shape[1], device=self.device)[None] < length[:, None]
        tensors['input_ids'] = torch.cat((tensors['input_ids'], suffix), dim=1)
        tensors['attention_mask'] = torch.cat((tensors['attention_mask'], mask.long()), dim=1)
        tensors['mm_token_type_ids'] = torch.cat((tensors['mm_token_type_ids'], torch.zeros_like(suffix)), dim=1)
        with active_adapter(self.base, policy), self.controller.cached_vision(mixed):
            hidden = self.base.model(**tensors, pixel_values=torch.zeros(1, device=self.device),
                                     use_cache=False).last_hidden_state[:, prefix-1:-1]
            # Restrict vocabulary projections to actual action tokens, including EOS.
            logits = self.base.lm_head(hidden[mask]).float() / temperature
            selected = -F.cross_entropy(logits, suffix[mask], reduction='none')
        return torch.zeros(len(length), device=self.device).index_add(
            0, mask.nonzero()[:, 0], selected)

    def message(self, attempt, variant='graph'):
        if attempt.failure:
            return None
        if self.mode == 'text':
            return ' '.join(attempt.text.split())
        graph = attempt.graph
        if variant == 'bag':
            graph = graph.model_copy(update={'edges': []})
        if variant == 'swap':
            reversed_edges = [e.model_copy(update={'source': e.target, 'target': e.source}) for e in graph.edges]
            graph = SceneGraph(nodes=graph.nodes, edges=reversed_edges)
        return compact_graph(graph)

    @torch.no_grad()
    def embed(self, messages):
        missing = list(dict.fromkeys(m for m in messages if m is not None and m not in self.vector_cache))
        for start in range(0, len(missing), 16):
            batch = missing[start:start+16]
            sequences = [torch.tensor(self.tokenizer.encode(
                self.reconstruction_instruction + m + '\nScene:', add_special_tokens=False)) for m in batch]
            length = torch.tensor([len(x) for x in sequences], device=self.device)
            ids = nn.utils.rnn.pad_sequence(sequences, batch_first=True, padding_value=self.pad).to(self.device)
            mask = (torch.arange(ids.shape[1], device=self.device)[None] < length[:, None]).long()
            with active_adapter(self.base, None):
                hidden = self.base.model.language_model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
            values = F.normalize(hidden[torch.arange(len(batch), device=self.device), length-1].float(), dim=-1)
            self.vector_cache.update(zip(batch, values.cpu(), strict=True))
        return torch.stack([self.vector_cache[m] if m is not None else
                            torch.zeros(self.base.config.text_config.hidden_size) for m in messages])
