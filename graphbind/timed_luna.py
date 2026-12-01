import json
import time
from .annotation_client import StructuredImageTeacher


class TimedLunaTeacher(StructuredImageTeacher):
    def _request(self,session,api_key,prompt,structure,encoded):
        content=[{"type":"input_text","text":prompt}]
        if encoded:
            content.append({"type":"input_image","image_url":f"data:image/jpeg;base64,{encoded}","detail":"high"})
        payload={"model":self.model.model,"input":[{"role":"user","content":content}],
            "reasoning":{"effort":self.model.reasoning_effort},"store":False,"stream":True,
            "text":{"format":{"type":"json_schema","name":"comparison","strict":True,"schema":structure}},
            "max_output_tokens":self.max_output_tokens}
        started=time.perf_counter()
        first=None
        final=None
        with session.post("https://api.openai.com/v1/responses",headers={"Authorization":f"Bearer {api_key}"},
                json=payload,stream=True,timeout=self.timeout) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if not line.startswith(b"data: "):
                    continue
                value=line[6:]
                if value==b"[DONE]":
                    continue
                event=json.loads(value)
                if event.get("type")=="response.output_text.delta" and event.get("delta") and first is None:
                    first=time.perf_counter()
                if event.get("type") in {"response.completed","response.incomplete","response.failed"}:
                    final=event["response"]
        finished=time.perf_counter()
        if final is None:
            raise RuntimeError("Streaming API response ended without a final response")
        usage=final.get("usage",{})
        reasoning=usage.get("output_tokens_details",{}).get("reasoning_tokens",0)
        visible=usage.get("output_tokens",0)-reasoning
        self.local.last_timing={"ttft_seconds":first-started if first is not None else None,
            "request_end_to_end_seconds":finished-started,"reasoning_tokens":reasoning,"visible_output_tokens":visible,
            "decode_tokens_per_second":max(0,visible-1)/(finished-first) if first is not None and finished>first else None}
        return final
