"""NLA-style graph generator with residual injection and a same-layer reconstructor."""
from contextlib import contextmanager

import torch
from torch import nn
from torch.nn import functional as F

from .latent_graph_lm import VisualLatents
from .nla_graph import Attempt, NativeGraphNLA, parse_lines, parse_message
from .nla_native_decoder import DECODER_BANKS, NativeSpatialDecoder
from .relational_adapters import active_adapter


class ContextualGraphNLA(NativeGraphNLA):
    def __init__(self, controller, rank, wire, layer, slots, graph_ids, read_image, scale=1.):
        super().__init__(controller,rank=rank,wire=wire,decoder_banks=DECODER_BANKS)
        self.layer,self.slots,self.scale=layer,slots,scale
        self.graph_ids,self.read_image=graph_ids,read_image
        self.bridge=None
        tokenizer=self.tokenizer
        text=controller.processor.apply_chat_template(
            [{'role':'user','content':'Frozen visual representation: [VISUAL_RESIDUAL]\n'+self.prompt}],
            tokenize=False,add_generation_prompt=True)
        a,b=text.split('[VISUAL_RESIDUAL]')
        self.prefix=tokenizer.encode(a,add_special_tokens=False)
        self.suffix=tokenizer.encode(b,add_special_tokens=False)

    def transfer_protocol(self, checkpoint):
        with torch.no_grad():
            for p,x in zip(self.parameters(),checkpoint['actor'],strict=True):p.copy_(x)

    def install_bridge(self, state, fixed_latents):
        if (state['layer'],state['slots'])!=(self.layer,self.slots):
            raise ValueError('Visual-token adapter was fitted in a different target space')
        # Retain only the fixed prompt/grid metadata, never a photo's feature tensors.
        self.visual_template=({k:v.clone() for k,v in fixed_latents.tensors.items()},
                              fixed_latents.revision,fixed_latents.prompt_hash,fixed_latents.spatial_merge_size)
        self.bridge={k:(x.to(self.device) if torch.is_tensor(x) else x) for k,x in state.items()}

    def predicted_visual(self, visual):
        if not isinstance(visual[0],torch.Tensor) or any(t.shape!=(1,self.bridge['input_mean'].numel()) for t in visual):
            raise ValueError('The adapter requires the configured contextual vector only')
        b=self.bridge
        x=torch.stack(visual).to(self.device,dtype=torch.float32).flatten(1)-b['input_mean']
        pooled=x@b['support'].T@b['dual']
        n,g=pooled.shape[0],b['grid']
        step=b['native_side']//g
        field=(pooled.reshape(n,g,g,-1).repeat_interleave(step,dim=1).repeat_interleave(step,dim=2)
               .reshape(n,b['native_side']**2,-1)+b['native_mean'])
        tensors,rev,prompt,merge=self.visual_template
        field=field.to(dtype=self.base.get_input_embeddings().weight.dtype)
        return [VisualLatents(tensors,z,[torch.zeros_like(z) for _ in range(3)],rev,
                              'contextual_adapter',prompt,merge) for z in field]

    @torch.no_grad()
    def visual_targets(self,records):
        with active_adapter(self.base,None):
            return self.read_image(self.controller,self,records)[self.layer][:,-self.slots:]

    def injections(self, visual):
        embed=self.base.get_input_embeddings()
        def boundary(tokens):
            return embed(torch.tensor(tokens,device=self.device))[None].expand(len(visual),-1,-1)
        return torch.cat((boundary(self.prefix),torch.stack(visual).to(self.device,dtype=embed.weight.dtype)*self.scale,
                          boundary(self.suffix)),dim=1)

    @torch.no_grad()
    def sample(self, latents, cap, temperature, policy='student', greedy=False, score=False):
        if self.bridge is not None:
            return super().sample(self.predicted_visual(latents),cap,temperature,policy,greedy,score)
        if score:
            raise ValueError('Use sampled-sequence likelihood replay')
        inp=self.injections(latents)
        mask=torch.ones(inp.shape[:2],dtype=torch.long,device=inp.device)
        self.base.model.rope_deltas=None
        with active_adapter(self.base,policy):
            tokens=self.base.generate(inputs_embeds=inp,attention_mask=mask,use_cache=True,
                max_new_tokens=cap,do_sample=not greedy,temperature=None if greedy else temperature,
                top_k=None if greedy else 0,top_p=None if greedy else 1.,
                pad_token_id=self.pad,eos_token_id=list(self.eos)).cpu()
        results=[]
        for seq in tokens:
            end=next((k+1 for k,x in enumerate(seq.tolist()) if x in self.eos),None)
            seq=seq[:end]
            text=self.tokenizer.decode(seq,skip_special_tokens=True)
            graph=None
            error='token cap' if end is None else None
            if end is not None:
                try:
                    graph=parse_lines(text) if self.wire in ('lines','rich_lines') else parse_message(text)
                except ValueError as exc:
                    error=str(exc)
            results.append(Attempt(seq,text,graph,error,None))
        return results

    def log_probabilities(self,latents,attempts,temperature,policy):
        if self.bridge is not None:
            return super().log_probabilities(self.predicted_visual(latents),attempts,temperature,policy)
        inp=self.injections(latents)
        labels=nn.utils.rnn.pad_sequence([a.tokens for a in attempts],batch_first=True,padding_value=self.pad).to(self.device)
        length=torch.tensor([len(a.tokens) for a in attempts],device=self.device)
        valid=torch.arange(labels.shape[1],device=self.device)[None,:]<length[:,None]
        inputs=torch.cat((inp,self.base.get_input_embeddings()(labels)),dim=1)
        full_mask=torch.cat((torch.ones(inp.shape[:2],device=self.device,dtype=torch.bool),valid),dim=1)
        with active_adapter(self.base,policy):
            sequence=self.base.model.language_model(inputs_embeds=inputs,attention_mask=full_mask.long(),
                use_cache=False).last_hidden_state[:,inp.shape[1]-1:-1]
            logits=self.base.lm_head(sequence[valid]).float()/temperature
        score=-F.cross_entropy(logits,labels[valid],reduction='none')
        return torch.zeros(len(attempts),device=self.device).index_add(0,valid.nonzero()[:,0],score)


@contextmanager
def truncated_residual(lm,depth):
    original=lm.layers
    if not 1<=depth<=len(original):
        raise ValueError('Contextual target layer is out of bounds')
    result=[]
    hook=original[depth-1].register_forward_hook(lambda _,args,out:result.append(out) and None)
    lm.layers=original[:depth]
    try:
        yield result
    finally:
        lm.layers=original
        hook.remove()


class ContextualDecoder(NativeSpatialDecoder):
    def __init__(self,parser,mean,calibration):
        nn.Module.__init__(self)
        self.parser=parser
        self.tokens=parser.slots
        width=mean.shape[-1]
        self.readouts=nn.ModuleDict({b:nn.Linear(width,width,device=parser.device) for b in DECODER_BANKS})
        self.register_buffer('mean',mean.to(parser.device))
        self.register_buffer('text_center',calibration['text_center'].to(parser.device))
        self.register_buffer('image_center',calibration['image_center'].to(parser.device))
        self.residual_scale=calibration['residual_scale']
        with torch.no_grad():
            for decoder in self.readouts.values():
                nn.init.eye_(decoder.weight)
                decoder.bias.zero_()
        self.readouts['spatial_initial'].requires_grad_(False)
        for parameter in self.parameters_for('spatial_initial'):parameter.requires_grad_(False)

    def tokens_for(self,code):
        return self.parser.graph_ids(self.parser.controller,code).to(self.parser.device)

    def decode(self,codes,bank):
        model=self.parser.base.model.language_model
        ids=nn.utils.rnn.pad_sequence(codes,batch_first=True,padding_value=self.parser.pad)
        length=torch.tensor([len(x) for x in codes],device=ids.device)
        mask=(torch.arange(ids.shape[1],device=ids.device)[None,:]<length[:,None]).long()
        with active_adapter(self.parser.base,bank),truncated_residual(model,self.parser.layer) as residual:
            model(input_ids=ids,attention_mask=mask,use_cache=False)
        at=length[:,None]+torch.arange(-self.tokens,0,device=ids.device)
        state=residual[0][torch.arange(len(codes),device=ids.device)[:,None],at]
        aligned=(state.float()-self.text_center)*self.residual_scale
        return self.readouts[bank](aligned)+self.image_center
