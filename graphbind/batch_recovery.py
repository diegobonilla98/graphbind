from pathlib import Path
import json
from .batch_teacher import BatchTeacher
from .graph_completion import CompletedGraph
from .graph_review import GraphCorrections, apply_corrections


class RecoveryBatchTeacher(BatchTeacher):
    def __init__(self, model, store, max_output_tokens=8192):
        super().__init__(model,store,max_output_tokens)
        self.cache=store.root/'parsed_final_message_v1'
        self.cache.mkdir(exist_ok=True)

    def _parse(self, raw: dict):
        messages=[item for item in raw.get('output',[]) if item.get('type')=='message']
        selected={**raw,'output':messages[-1:]}
        usage,metadata,text=super()._parse(selected)
        metadata.update(parsing_policy='last_assistant_message_v1',assistant_message_count=len(messages))
        return usage,metadata,text

    def generate(self, prompt, schema, image_path=None, json_schema=None):
        original=prompt
        graph=None
        if schema is GraphCorrections:
            for position in range(len(prompt)):
                if prompt[position:position+9]=='{"nodes":':
                    value,_=json.JSONDecoder().raw_decode(prompt[position:])
                    graph=CompletedGraph.model_validate(value)
                    break
        for attempt in range(5):
            try:
                result,metadata=super().generate(prompt,schema,image_path,json_schema)
                if graph is not None:apply_corrections(graph,result)
                return result,metadata
            except (ValueError,RuntimeError) as error:
                if isinstance(error,RuntimeError) and str(error)!='OpenAI output was incomplete or blocked':raise
                if attempt==4:raise
                prompt=original+f'\nRepair attempt {attempt+1}. Return one concise JSON object only, no commentary or drafts. Correct this validation failure without removing regions or inventing IDs: '+str(error)
                if 'result' in locals():prompt+='\nPrevious invalid edits:\n'+result.model_dump_json()
        raise RuntimeError('Recovery attempts exhausted')
