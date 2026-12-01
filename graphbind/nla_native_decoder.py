"""Trainable graph-only reconstruction of the final frozen spatial activation field."""
import torch
from torch import nn
from torch.nn import functional as F

from .graph_canonical import canonical_graph_json
from .nla_graph import parse_message
from .relational_adapters import AdapterBankLinear, active_adapter, bank_parameters

DECODER_BANKS = ('spatial_joint', 'spatial_control', 'spatial_initial')
DECODER_PROMPT = ('Reconstruct frozen visual features from this complete symbolic scene graph. '
                  'References express connectivity only. Omitted facts are unspecified.\n')

def spatial_regions(field,grid=3):
    """Non-overlapping region means of the original square raster, in native units."""
    side = int(field.shape[-2]**.5)
    tile = side//grid
    if side**2!=field.shape[-2] or tile*grid!=side:
        raise ValueError('Region grid does not tile the native feature raster')
    return field.reshape(*field.shape[:-2], grid,tile,grid,tile,field.shape[-1]).mean((-4,-2))

class SpatialGraphReadout(nn.Module):
    def __init__(self, hidden, tokens, channels, cross_width=0):
        super().__init__()
        self.queries = nn.Parameter(torch.empty(tokens, hidden))
        self.norm = nn.LayerNorm(hidden)
        self.projection = nn.Linear(hidden, channels)
        self.cross = None
        if cross_width:
            self.cross = nn.ModuleDict({
                'query':nn.Linear(hidden,cross_width,bias=False),
                'key':nn.Linear(hidden,cross_width,bias=False),
                'value':nn.Linear(hidden,cross_width,bias=False),
                'output':nn.Sequential(nn.LayerNorm(cross_width),nn.Linear(cross_width,channels,bias=False)),
            })
            nn.init.zeros_(self.cross['output'][-1].weight)

    def forward(self, h, text=None, visible=None):
        h=self.norm(h.float())
        output=self.projection(h)
        if self.cross is not None:
            z=self.cross
            attended=F.scaled_dot_product_attention(z['query'](h)[:,None],z['key'](text.float())[:,None],
                z['value'](text.float())[:,None],attn_mask=visible[:,None,None,:])[:,0]
            output=output+z['output'](attended)
        return output


class NativeSpatialDecoder(nn.Module):
    def __init__(self, parser, contract, source, calibration, train_mean, cross_width=0):
        super().__init__()
        self.parser = parser
        self.tokens = contract.tokens
        hidden = parser.base.config.text_config.hidden_size
        self.readouts = nn.ModuleDict({name:SpatialGraphReadout(hidden, self.tokens, contract.channels,cross_width)
                                       for name in DECODER_BANKS}).to(parser.device)
        self.register_buffer('mean', train_mean.to(parser.device))
        old_mean = source['spatial_mean'][0]
        scale = float(calibration['scales']['graph'])
        old_center = calibration['train_mean']
        self.register_buffer('offset', (old_mean-old_mean.mean(0,keepdim=True)).to(parser.device)*scale
                             + (1-scale)*old_center.to(parser.device))
        self.initialize(source, contract.channels, scale)
        # Keep both trained arms initialized identically, including the new attention branch.
        for bank in ('spatial_control','spatial_initial'):
            self.readouts[bank].load_state_dict(self.readouts['spatial_joint'].state_dict())

    @torch.no_grad()
    def initialize(self, state, channels, scale):
        prefix = 'readouts.spatial_graph.'
        for name, head in self.readouts.items():
            head.load_state_dict({'queries':state[prefix+'queries'],
                                  'norm.weight':state[prefix+'norm.weight'], 'norm.bias':state[prefix+'norm.bias'],
                                  'projection.weight':state[prefix+'projection.weight'][:channels]*scale,
                                  'projection.bias':state[prefix+'projection.bias'][:channels]*scale},strict=False)
            if name=='spatial_initial':
                head.requires_grad_(False)
        for name,module in self.parser.base.named_modules():
            if isinstance(module,AdapterBankLinear):
                for bank in DECODER_BANKS:
                    module.a[bank].copy_(state[f'base.{name}.a.spatial_graph'])
                    module.b[bank].copy_(state[f'base.{name}.b.spatial_graph'])
        for p in bank_parameters(self.parser.base,'spatial_initial'):
            p.requires_grad_(False)

    def parameters_for(self, bank):
        return list(self.readouts[bank].parameters())+bank_parameters(self.parser.base,bank)

    def tokens_for(self, message):
        # All bytes entering the decoder describe the graph. The chat template and query positions are shared constants.
        content = DECODER_PROMPT+canonical_graph_json(parse_message(message))
        text = self.parser.controller.processor.apply_chat_template(
            [{'role':'user','content':content}], tokenize=False, add_generation_prompt=True)
        ids = self.parser.tokenizer.encode(text,add_special_tokens=False)
        if len(ids)+self.tokens > self.parser.base.config.text_config.max_position_embeddings:
            raise ValueError('Complete graph exceeds pretrained decoder context')
        return torch.tensor(ids,device=self.parser.device)

    def decode(self, codes, bank):
        head = self.readouts[bank]
        embedding = self.parser.base.get_input_embeddings()
        rows = [embedding(ids) for ids in codes]
        sequences = [torch.cat((row,head.queries.to(row.dtype))) for row in rows]
        inputs = nn.utils.rnn.pad_sequence(sequences,batch_first=True)
        lengths = torch.tensor([len(s) for s in sequences],device=inputs.device)
        mask = (torch.arange(inputs.shape[1],device=inputs.device)[None,:]<lengths[:,None]).long()
        with active_adapter(self.parser.base,bank):
            h = self.parser.base.model.language_model(inputs_embeds=inputs,attention_mask=mask,
                                                       use_cache=False,return_dict=True).last_hidden_state
        at = lengths[:,None]-self.tokens+torch.arange(self.tokens,device=inputs.device)[None,:]
        query=h[torch.arange(len(codes),device=inputs.device)[:,None],at]
        if head.cross is not None:
            width=max(map(len,codes))
            visible=torch.arange(width,device=inputs.device)[None,:]<(lengths-self.tokens)[:,None]
            result=head(query,h[:,:width],visible)
        else:
            result=head(query)
        return result+self.offset

    def costs(self, codes, targets, bank, variance, base=None, backward=False, coarse_weight=0.,
              coarse_results=None, reward_results=None):
        n = len(codes)
        if base is None:
            base = ((targets-self.mean).square().mean((1,2))/variance).detach()
        result = base.clone()
        if coarse_results is not None or coarse_weight:
            coarse = spatial_regions(targets-self.mean).square().mean((1,2,3))/variance
        positions = [i for i,c in enumerate(codes) if c is not None]
        if not positions:
            if coarse_results is not None:
                coarse_results.append(coarse.detach())
            if reward_results is not None:
                reward_results.append(result+coarse_weight*coarse if coarse_weight else result)
            return result
        # Score each reconstructed field once and reuse its pre-update distortion for the actor reward.
        preds = self.decode([codes[i] for i in positions],bank)
        error=preds-targets[positions]
        loss = error.square().mean((1,2))/variance
        objective=loss
        if coarse_results is not None or coarse_weight:
            region_loss=spatial_regions(error).square().mean((1,2,3))/variance
            coarse[positions]=region_loss.detach()
            if coarse_weight:
                objective=loss+coarse_weight*region_loss
        if not torch.isfinite(loss).all():
            raise FloatingPointError(f'{bank} reconstruction loss is nonfinite')
        if backward:
            (objective.sum()/n).backward()
        result[positions] = loss.detach()
        if coarse_results is not None:
            coarse_results.append(coarse.detach())
        if reward_results is not None:
            reward_results.append(result+coarse_weight*coarse if coarse_weight else result)
        return result

    def learned_state(self):
        return {'readouts':self.readouts.state_dict(),
                'banks':{name:[p.detach() for p in bank_parameters(self.parser.base,name)]
                         for name in DECODER_BANKS}}

    @torch.no_grad()
    def restore(self, state):
        self.readouts.load_state_dict(state['readouts'])
        for name,values in state['banks'].items():
            for p,v in zip(bank_parameters(self.parser.base,name),values,strict=True):
                p.copy_(v)
