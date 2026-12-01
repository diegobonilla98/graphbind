from pathlib import Path
import re
import time
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor
from transformers.generation.streamers import BaseStreamer
from .vlm_comparison import ComparisonTask


class BatchTokenTimer(BaseStreamer):
    def __init__(self):
        self.prompt=True
        self.times=[]

    def put(self,value):
        if self.prompt:
            self.prompt=False
            return
        self.times.append(time.perf_counter())

    def end(self):
        pass


class TransformersVLM:
    def __init__(self,model: dict,settings: dict):
        self.processor=AutoProcessor.from_pretrained(model['path'],local_files_only=True)
        self.processor.tokenizer.padding_side='left'
        self.model=AutoModelForImageTextToText.from_pretrained(model['path'],dtype=torch.bfloat16,
            device_map='cuda',attn_implementation='sdpa',local_files_only=True).eval()
        self.eos=set(self.model.generation_config.eos_token_id)

    @torch.inference_mode()
    def generate(self,tasks: list[ComparisonTask],warmup=False):
        started=time.perf_counter()
        conversations=[]
        for task in tasks:
            with Image.open(task.image_path) as source:
                image=source.convert('RGB');image.thumbnail((1024,1024))
            conversations.append([{'role':'user','content':[{'type':'text','text':task.prompt},{'type':'image','image':image}]}])
        inputs=self.processor.apply_chat_template(conversations,tokenize=True,return_dict=True,return_tensors='pt',
            padding=True,add_generation_prompt=True,enable_thinking=False,images_kwargs={'max_soft_tokens':1120}).to('cuda')
        input_length=inputs['input_ids'].shape[1]
        prompt_tokens=inputs['attention_mask'].sum(1).tolist()
        timer=BatchTokenTimer()
        generation_started=time.perf_counter()
        sequences=self.model.generate(**inputs,max_new_tokens=max(t.max_tokens for t in tasks),do_sample=False,
            streamer=timer,cache_implementation='dynamic')
        torch.cuda.synchronize()
        elapsed=time.perf_counter()-started
        rows=[]
        for i,task in enumerate(tasks):
            ids=sequences[i,input_length:].tolist()
            stop=next((j+1 for j,x in enumerate(ids) if x in self.eos),len(ids))
            ids=ids[:stop]
            raw=self.processor.tokenizer.decode(ids,skip_special_tokens=False)
            finish='stop' if ids and ids[-1] in self.eos else 'length'
            text=self.processor.tokenizer.decode(ids,skip_special_tokens=True).strip()
            fence=re.fullmatch(r'```(?:json)?\s*([\s\S]*?)\s*```',text)
            if fence:text=fence.group(1)
            error=None;parsed=None
            if finish!='stop':error='Incomplete generation: length'
            else:
                try:parsed=task.schema.model_validate_json(text).model_dump()
                except ValueError as invalid:error=str(invalid)
            first=timer.times[0] if timer.times else generation_started
            last=timer.times[min(stop,len(timer.times))-1] if timer.times else first
            rows.append({'task_id':task.id,'kind':task.kind,'image_id':task.image_id,'task_fingerprint':task.fingerprint(),
                'parsed':parsed,'error':error,'text':text,'raw_text':raw,'finish_reason':finish,
                'prompt_tokens':prompt_tokens[i],'output_tokens':stop,'metrics':{
                    'first_token_latency':first-started,'first_token_ts':first,'last_token_ts':last},
                'ttft_seconds':first-started,'decode_tokens_per_second':max(0,stop-1)/(last-first) if last>first else None,
                'batch_end_to_end_seconds':elapsed,'batch_size':len(tasks),'warmup':warmup,'backend':'transformers_bf16_sdpa_unconstrained_json',
                'image_max_soft_tokens':1120})
        return rows,elapsed
