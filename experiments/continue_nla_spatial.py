"""Complete the live run before handing its GPU to the richer spatial training iteration."""
import argparse
import math
from pathlib import Path
import subprocess
import sys
import time

from experiments.train_nla_spatial_joint import read
from graphbind.image_data import atomic_json, image_sha256


def evaluate_final(previous, state):
    step=state['step']
    latest=read(previous/'latest.json')
    if step!=state['target_steps'] or latest['step']!=step or state['stage']!='completed':
        raise ValueError('The incumbent did not complete its scheduled updates')
    checkpoint=previous/latest['path']
    val=previous/f'validation-{step:06}.json'
    data=read(val)
    examples=data['examples']
    if len(examples)!=read(previous/'settings.json')['settings']['validation_families']:
        raise ValueError('Final checkpoint requires the complete held split')
    baseline=math.fsum(r['base'] for r in examples)
    for policy,arms in data['summary']['absolute_fve'].items():
        for arm,value in arms.items():
            replay=1-math.fsum(r[policy]['losses'][arm] for r in examples)/baseline
            if not math.isclose(value,replay,abs_tol=1e-10):
                raise ValueError(f'Final validation FVE replay disagrees for {policy}/{arm}')
    return {'checkpoint':str(checkpoint),'checkpoint_sha256':image_sha256(checkpoint),
            'validation':str(val),'validation_sha256':image_sha256(val),'summary':data['summary']}


def run(previous, unit, config, next_run, status):
    while True:
        state=read(previous/'state.json')
        active=subprocess.run(['systemctl','--user','is-active','--quiet',unit],check=False).returncode==0
        if not active:
            state=read(previous/'state.json')
            break
        atomic_json(status,{'stage':'waiting_for_incumbent','current_step':state.get('step'),
                           'target_steps':state['target_steps'],'next_config':str(config),'next_run':str(next_run)})
        time.sleep(60)
    if state.get('stage')!='completed':
        atomic_json(status,{'stage':'incumbent_requires_recovery','last_state':state})
        raise RuntimeError('The incumbent exited before completion. Its checkpoint and journal are available for recovery.')
    receipt=evaluate_final(previous,state)
    atomic_json(previous/'final_checkpoint_verification.json',receipt)
    atomic_json(status,{'stage':'running_rich_iteration','previous_final':receipt,'next_run':str(next_run)})
    train=[sys.executable,'-u','-m','experiments.train_nla_spatial_joint',str(config),str(next_run)]
    child=subprocess.Popen(train)
    from experiments.report_nla_spatial_joint import run as render
    while child.poll() is None:
        if (next_run/'training.jsonl').exists():
            render(next_run)
        try:
            child.wait(timeout=45)
        except subprocess.TimeoutExpired:
            pass
    if (next_run/'training.jsonl').exists():
        render(next_run)
    result=read(next_run/'state.json') if (next_run/'state.json').exists() else {}
    atomic_json(status,{'stage':'rich_iteration_exited','previous_final':receipt,'trainer_exit':child.returncode,
                        'last_state':result,'next_run':str(next_run)})
    if child.returncode or result.get('stage')!='completed':
        raise RuntimeError('The rich iteration exited before completion')
    atomic_json(next_run/'final_checkpoint_verification.json',evaluate_final(next_run,result))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('previous',type=Path)
    p.add_argument('unit')
    for name in ('config','next_run','status'):
        p.add_argument(name,type=Path)
    run(**vars(p.parse_args()))
