"""Render live learning curves from training and validation receipts."""
import argparse
import json
from pathlib import Path
from statistics import mean, median
import subprocess
import time

from graphbind.image_data import atomic_json


def records(path):
    if not path.exists():
        return []
    with path.open() as f:
        return [json.loads(line) for line in f if line.endswith('\n')]


def communication_report(path, validation):
    settings_path=path/'settings.json'
    if not settings_path.exists():
        return []
    cap=json.loads(settings_path.read_text())['settings']['cap']
    rows=[]
    for entry in validation:
        step=entry['step']
        examples=json.loads((path/f'validation-{step:06}.json').read_text())['examples']
        for policy in ('student','reference'):
            attempts=[r[policy] for r in examples]
            messages=[json.loads(r['message']) for r in attempts if r['message'] is not None]
            valid=len(messages)
            rows.append({'step':step,'policy':policy,'families':len(attempts),'valid':valid,
                'token_cap':cap,'cap_failures':sum(r['failure']=='token cap' for r in attempts),
                'median_rollout_tokens':median(len(r['sample_tokens']) for r in attempts),
                'canonical_attributes_per_valid':sum(len(attrs) for g in messages for _,attrs in g['n'])/max(1,valid),
                'canonical_entities_per_valid':sum(len(g['n']) for g in messages)/max(1,valid),
                'canonical_edges_per_valid':sum(len(g['e']) for g in messages)/max(1,valid)})
    return rows


def run(path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    training=records(path/'training.jsonl')
    val=records(path/'validation.jsonl')
    warm=records(path/'warm_training.jsonl')
    figures,axes=plt.subplots(3,2,figsize=(11,10))
    axes=axes.flatten()
    if training:
        x=[r['step'] for r in training]
        for field,label in (('absolute_fve_joint','Joint'),('absolute_fve_control','Decoder only')):
            y=[100*mean(r[field] for r in training[max(0,k-15):k+1]) for k in range(len(x))]
            axes[0].plot(x,y,label=label)
        axes[2].plot(x,[100*mean(r['valid']/r['attempts'] for r in training[max(0,k-15):k+1])
                        for k in range(len(x))],label='Joint')
        axes[2].plot(x,[100*mean(r['control_valid']/r['attempts'] for r in training[max(0,k-15):k+1])
                        for k in range(len(x))],label='Frozen generator')
        axes[5].plot(x,[mean(r['mean_tokens'] for r in training[max(0,k-15):k+1])
                        for k in range(len(x))],label='Joint')
    for n in sorted({r['families'] for r in val}):
        group=[r for r in val if r['families']==n]
        for policy,head,label in (('student','spatial_joint','Joint'),('reference','spatial_control','Decoder only')):
            axes[1].plot([r['step'] for r in group],[100*r['absolute_fve'][policy][head] for r in group],
                         'o-',label=f'{label}, {n} photos')
            axes[4].plot([r['step'] for r in group],[r['raw_mse'][policy][head] for r in group],
                         'o-',label=f'{label}, {n} photos')
        for field,label in (('generator_gain_fixed_initial_decoder','Generator with initial decoder'),
                            ('matched_joint_gain','Joint minus decoder only')):
            y=[100*r[field]['estimate'] for r in group]
            lo=[100*r[field]['ci95'][0] for r in group]
            hi=[100*r[field]['ci95'][1] for r in group]
            x=[r['step'] for r in group]
            axes[3].plot(x,y,'o-',label=f'{label}, {n} photos')
            axes[3].fill_between(x,lo,hi,alpha=.15)
    for ax,title,unit in zip(axes,('Training reconstruction','Validation reconstruction','Valid training graphs',
                                   'Paired validation gains','Validation reconstruction error','Training communication cost'),
                             ('% FVE','% FVE','% valid','FVE points','Raw MSE','Sample tokens'),strict=True):
        ax.set(title=title,xlabel='Joint optimizer step',ylabel=unit)
        ax.grid(alpha=.25)
        handles,_=ax.get_legend_handles_labels()
        if handles:
            ax.legend(fontsize=8)
    figures.tight_layout()
    tmp=path/'learning_curves.tmp.png'
    figures.savefig(tmp,dpi=155)
    plt.close(figures)
    tmp.replace(path/'learning_curves.png')
    if warm:
        fig, panels = plt.subplots(1,2,figsize=(10,3.8))
        for ax, key, label in zip(panels,('token_cross_entropy','raw_mse'),
                                  ('Generator token cross-entropy','Decoder raw MSE'),strict=True):
            ax.plot([r['step'] for r in warm],
                    [mean(r[key] for r in warm[max(0,k-7):k+1]) for k in range(len(warm))])
            ax.set(title=label,xlabel='Warm-start update')
            ax.grid(alpha=.25)
        fig.tight_layout()
        temp=path/'warm_learning_curves.tmp.png'
        fig.savefig(temp,dpi=155)
        plt.close(fig)
        temp.replace(path/'warm_learning_curves.png')
    atomic_json(path/'learning_curves.json',{'training_steps':len(training),
        'latest_training_record':training[-1] if training else None,'validation':val,
        'communication':communication_report(path,val),'warm_start':warm})


def watch(path, unit):
    previous=None
    while True:
        files=(path/'training.jsonl',path/'validation.jsonl',path/'warm_training.jsonl')
        stamp=tuple(f.stat().st_mtime_ns if f.exists() else None for f in files)
        if previous!=stamp:
            run(path)
            previous=stamp
        result=subprocess.run(['systemctl','--user','is-active','--quiet',unit],check=False)
        if result.returncode!=0:
            run(path)
            break
        time.sleep(45)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('run_dir',type=Path)
    p.add_argument('--watch-unit')
    args=p.parse_args()
    watch(args.run_dir,args.watch_unit) if args.watch_unit else run(args.run_dir)
