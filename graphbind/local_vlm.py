from dataclasses import asdict
from pathlib import Path
import json
import time
from PIL import Image
from vllm import LLM, SamplingParams
from vllm.sampling_params import StructuredOutputsParams
from .annotation_client import strict_json_schema
from .vlm_comparison import ComparisonTask


class LocalVLM:
    def __init__(self, model: dict, settings: dict):
        self.llm = LLM(model=model["path"],model_impl=model["model_impl"],dtype="bfloat16",
            max_model_len=settings["max_model_len"],max_num_seqs=settings["max_num_seqs"],
            gpu_memory_utilization=model["gpu_memory_utilization"],enable_prefix_caching=False,
            limit_mm_per_prompt={"image":1},mm_processor_cache_gb=0,seed=settings["seed"],
            mm_processor_kwargs={"max_pixels":1048576} if model["model_impl"]=="auto" else None,
            compilation_config={"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,5]},
            disable_log_stats=False,enable_chunked_prefill=True,max_num_batched_tokens=8192)
        self.seed=settings["seed"]

    def generate(self, tasks: list[ComparisonTask], warmup=False):
        started=time.perf_counter()
        conversations=[]
        for task in tasks:
            with Image.open(task.image_path) as source:
                image=source.convert("RGB")
                image.thumbnail((1024,1024))
            conversations.append([{"role":"user","content":[{"type":"text","text":task.prompt},
                {"type":"image_pil","image_pil":image}]}])
        params=[SamplingParams(temperature=0,max_tokens=task.max_tokens,seed=self.seed,
            structured_outputs=StructuredOutputsParams(json=strict_json_schema(task.schema.model_json_schema()))) for task in tasks]
        results=self.llm.chat(conversations,sampling_params=params,use_tqdm=False,chat_template_kwargs={"enable_thinking":False})
        elapsed=time.perf_counter()-started
        rows=[]
        for task,result in zip(tasks,results):
            out=result.outputs[0]
            metrics=asdict(result.metrics) if result.metrics is not None else {}
            prompt_tokens=len(result.prompt_token_ids or [])
            output_tokens=len(out.token_ids)
            prefill=metrics.get("first_token_ts",0)-metrics.get("scheduled_ts",0)
            decode=metrics.get("last_token_ts",0)-metrics.get("first_token_ts",0)
            error=None
            parsed=None
            if out.finish_reason!="stop":
                error=f"Incomplete generation: {out.finish_reason}"
            else:
                try:
                    parsed=task.schema.model_validate_json(out.text).model_dump()
                except ValueError as invalid:
                    error=str(invalid)
            rows.append({"task_id":task.id,"kind":task.kind,"image_id":task.image_id,"task_fingerprint":task.fingerprint(),
                "parsed":parsed,"error":error,"text":out.text,"finish_reason":out.finish_reason,
                "prompt_tokens":prompt_tokens,"output_tokens":output_tokens,"metrics":metrics,
                "ttft_seconds":metrics.get("first_token_latency"),
                "engine_prefill_seconds":prefill,"engine_prefill_tokens_per_second":prompt_tokens/prefill if prefill>0 else None,
                "decode_tokens_per_second":max(0,output_tokens-1)/decode if decode>0 else None,
                "batch_end_to_end_seconds":elapsed,"batch_size":len(tasks),"warmup":warmup})
        return rows,elapsed
