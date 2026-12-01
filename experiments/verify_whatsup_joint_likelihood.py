"""Compare cached-generation token probabilities with full policy replay on a photographed trace."""
import json
from collections import defaultdict

import torch

from experiments.probe_whatsup_free_graph import PROMPT, SCHEMA, TOKEN_CAP, parse
from experiments.probe_whatsup_joint import OUT, SOURCE, TEMPERATURE
from experiments import probe_whatsup_joint as pilot
from experiments.probe_whatsup_free_graph import OUT as FREE
from experiments.train_relational_residual import SETTINGS
from graphbind.image_data import atomic_json, image_sha256
from graphbind.json_grammar import JSONGrammar
from graphbind.latent_graph_lm import LatentGraphLM
from graphbind.latent_graph_policy import (GraphPolicyTrace, PolicyLowRank, adapters_enabled,
                                         attach_policy_adapters, conditional_token_log_probs)
from graphbind.relational_features import NativeFeatureContract, extract_native_features


def run():
    protocol_path = OUT/'protocol.json'
    protocol = json.loads(protocol_path.read_text())
    logged = json.loads((OUT/'qualification.json').read_text())
    first = next(r for r in logged if r['qualified'])
    row = next(r for r in protocol['qualification'] if r['name']==first['name'])
    spec = NativeFeatureContract()
    settings = json.loads(SETTINGS.read_text())
    controller = LatentGraphLM(spec.model_id,spec.revision,max_pixels=spec.image_side**2,
                              local_model_path=settings['local_model_path'])
    image = SOURCE/'pixels'/row['name']
    record = extract_native_features(controller,image,spec)
    cache = torch.load(SOURCE/'qwen_native.pt',map_location='cpu',weights_only=True,mmap=True)
    if record.image_sha256!=row['sha256'] or not torch.equal(record.levels,cache['targets'][row['cache_index']]):
        raise ValueError('The likelihood trace does not use the registered frozen image target')
    latents = controller.retask(record.latents,PROMPT)
    checkpoint_path = OUT/'checkpoints.pt'
    checkpoint = torch.load(checkpoint_path,map_location='cpu',weights_only=True)
    if checkpoint['contract']!=spec.fingerprint():
        raise ValueError('The learned policy checkpoint uses a different reconstruction target')
    attach_policy_adapters(controller.model.model.language_model,rank=8)
    actor = [p for module in controller.model.modules() if isinstance(module,PolicyLowRank)
             for p in (module.lora_a,module.lora_b)]
    with torch.no_grad():
        for p,v in zip(actor,checkpoint['actor'],strict=True):
            p.copy_(v)
    eos = controller.model.generation_config.eos_token_id
    eos = [eos] if isinstance(eos,int) else list(eos)
    controller.grammar = JSONGrammar(controller.processor.tokenizer,sorted(eos))
    inputs = {k:v.to(controller.device) for k,v in latents.tensors.items()}
    first_position = inputs['input_ids'].shape[-1]
    receipts = []
    for saved in first['attempts']:
        with torch.inference_mode(),adapters_enabled(controller.model,False),controller.cached_vision(latents):
            torch.manual_seed(saved['seed'])
            out = controller.model.generate(**inputs,pixel_values=torch.zeros(1,device=controller.device),
                do_sample=True,max_new_tokens=TOKEN_CAP,use_cache=True,temperature=TEMPERATURE,top_p=1.,top_k=0,
                prefix_allowed_tokens_fn=controller.grammar.prefix_function(SCHEMA),
                return_dict_in_generate=True,output_scores=True)
        tokens = out.sequences[0,first_position:].cpu()
        exact = tokens.tolist()==saved['tokens']
        if int(tokens[-1]) not in eos:
            raise ValueError('The likelihood replay did not finish a complete generated trajectory')
        parse(controller.processor.tokenizer.decode(tokens,skip_special_tokens=True))
        live = torch.stack([(logits[0].float().log_softmax(0)[int(token)]).cpu()
                            for logits,token in zip(out.scores,tokens,strict=True)])
        trace = GraphPolicyTrace(latents,tokens,SCHEMA,TEMPERATURE,True)
        replay = conditional_token_log_probs(controller,trace,reference=True).cpu()
        with torch.inference_mode():
            active = conditional_token_log_probs(controller,trace).cpu()
        diffs = (replay-live).abs()
        receipts.append({'seed':saved['seed'],'exact_tokens':exact,'token_count':len(tokens),
            'generation_log_probability':float(live.sum()),'replay_log_probability':float(replay.sum()),
            'mean_absolute_token_error':float(diffs.mean()),'max_absolute_token_error':float(diffs.max()),
            'signed_sequence_replay_error':float((replay-live).sum()),
            'trained_sequence_log_ratio_nats':float((active-replay).sum()),
            'generation_log_probabilities':live.tolist(),'replayed_log_probabilities':replay.tolist()})
    atomic_json(OUT/'likelihood_replay.json',{'protocol_sha256':image_sha256(protocol_path),'image':row['name'],
        'checkpoint_sha256':image_sha256(checkpoint_path),'native_contract':spec.fingerprint(),'scope':'Exact named-field graph tokens from a frozen native '
        'qualification group. Compare processed cache-based generation scores with full forward likelihood '
        'replay at the same grammar temperature. Score those sequences under the updated adapter as well. '
        'BF16 execution can differ numerically. This is a training image.', 'attempts':receipts})
    evaluate_hard(controller,spec,cache,checkpoint,protocol)


def evaluate_hard(controller,spec,cache,checkpoint,protocol):
    destination = OUT/'previously_inspected_challenge'
    destination.mkdir(exist_ok=False)
    old = json.loads((FREE/'result.json').read_text())['per_photo']
    families = defaultdict(list)
    for row in old:
        families[row['family']].append(row)
    challenge = sorted(families,key=lambda k:(sum(r['arms']['greedy']['exact'] for r in families[k]),
                                             pilot.rank_hash('challenge',k)))[:3]
    registered = json.loads((SOURCE/'protocol.json').read_text())['rows']
    rows = [r | {'cache_index':i} for i,r in enumerate(registered)
            if r['subset']=='clevr' and r['family'] in challenge]
    hidden = {r['family'] for name in ('fit','qualification','held') for r in protocol[name]}
    if len(rows)!=12 or set(challenge)&hidden:
        raise ValueError('Challenge families overlap fitting, qualification or the first held comparison')
    atomic_json(destination/'protocol.json',{'families':challenge,'rows':rows,
        'source_parser_results':image_sha256(FREE/'result.json'),
        'pilot_checkpoint_sha256':image_sha256(OUT/'checkpoints.pt'),
        'scope':'Post hoc challenge for the observed 24/24 ceiling. Select three whole families with '
                'the fewest exact greedy graphs in the previous frozen development experiment, then '
                'break ties by the locked seed hash. Excluded from all pilot fits and updates. Use '
                'actual matched draws at pilot temperature and both unchanged saved decoders.'})
    fit = protocol['fit']
    decoder = pilot.TabletopDecoder(fit,cache['targets'][[r['cache_index'] for r in fit]],controller.device)
    heads = {k:v.to(controller.device) for k,v in checkpoint['decoder'].items()}
    old_out = pilot.OUT
    try:
        pilot.OUT = destination
        photos = pilot.evaluate(controller,spec,cache,decoder,heads,rows)
        estimate,paired = pilot.summary(photos)
    finally:
        pilot.OUT = old_out
    atomic_json(destination/'result.json',{'families':challenge,'held':estimate,'paired':paired})
    atomic_json(destination/'state.json',{'stage':'complete','photos':len(rows)})


if __name__=='__main__':
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
