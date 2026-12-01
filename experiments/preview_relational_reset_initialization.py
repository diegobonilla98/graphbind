from pathlib import Path
import json
import time
import torch
from graphbind.image_data import atomic_json
from graphbind.latent_graph_lm import GraphSampleError,LatentGraphLM
from graphbind.latent_graph_reporting import render_semantic_graphs
from graphbind.pretraining_pilot import PilotNotifications
from graphbind.relational_autoencoder import RelationalFeatureAutoencoder
from graphbind.relational_data import prepare_reset_selection,reset_vocabulary
from graphbind.relational_evaluation import feature_for
from graphbind.relational_features import NativeFeatureContract

CONFIG=Path(__file__).resolve().parents[1]/'configs/relational_reset.json'


@torch.inference_mode()
def preview(settings: dict) -> dict:
    torch.set_num_threads(settings['cpu_threads']);torch.manual_seed(settings['seed'])
    output=Path(settings['output_dir']);contract=NativeFeatureContract();started=time.monotonic()
    rows=prepare_reset_selection(settings)['splits']['dev'];chosen=[];seen=set()
    for row in rows:
        if row['source_group'] not in seen:chosen.append(row);seen.add(row['source_group'])
        if len(chosen)==3:break
    controller=LatentGraphLM(settings['model_id'],settings['revision'],local_model_path=settings['local_model_path'],max_pixels=contract.image_side**2)
    model=RelationalFeatureAutoencoder(controller,reset_vocabulary(settings),contract,settings['adapter_rank'],settings['context_limit'])
    notifier=PilotNotifications(output,settings['telegram']);records=[]
    try:
        for arm in ['pooled','spatial']:
            examples=[]
            for row in chosen:
                destination=output/'initialization_predictions'/f'{arm}_{row["id"].replace(":","_")}.json'
                if destination.exists():record=json.loads(destination.read_text())
                else:
                    before=time.monotonic()
                    try:
                        graph,trace=model.generate_graph(feature_for(row,output,contract),arm,False,token_budget=settings['generation_token_budget'])
                        record={'id':row['id'],'family':row['source_group'],'arm':arm,'prediction':graph.model_dump(),
                            'image_path':str(output/'pixels'/Path(row['image_path']).name),'raw_text':controller.last_generation.get('text'),
                            'generated_tokens':len(trace.tokens),'seconds':time.monotonic()-before,'status':'valid_complete_graph',
                            'scope':'Actual native image features -> pretrained initial relational parser. No source annotations/boxes/proposals enter prediction. Before any warmstart or joint training; not a trained autoencoder accuracy claim.'}
                    except (GraphSampleError,ValueError,TypeError) as error:
                        record={'id':row['id'],'arm':arm,'status':'failed_graph','error':str(error),'raw_text':controller.last_generation.get('text')}
                    atomic_json(destination,record)
                records.append(record)
                if record['status']=='valid_complete_graph':examples.append(record)
            if examples:
                picture=output/f'initialization_{arm}.png'
                render_semantic_graphs(examples,picture,f'Pretrained initialization: {arm} features -> relational graph',
                    'BEFORE warmstarts. Actual edges/instances; unverified predictions, not a trained autoencoder result.')
                notifier.send(f'GraphBind initial {arm} relational parser, three fixed development images. Real native features only, no annotation inventory. These are BEFORE training; complete graphs/failed outputs retained. Main graph-to-SAME-feature warmstarts follow the passed native tests.',photo=picture)
        result={'records':records,'seconds':time.monotonic()-started,'before_training':True}
        atomic_json(output/'initialization_predictions.json',result);return result
    finally:notifier.close()


if __name__=='__main__':preview(json.loads(CONFIG.read_text()))
