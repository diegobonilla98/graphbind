"""Isolate edge-update direction by matching its magnitude across bindings."""
import argparse
from math import fsum, sqrt
from pathlib import Path
import shutil

from experiments.probe_nla_same_decoder import result_for
from experiments.probe_nla_spatial import read
from graphbind.image_data import atomic_json, image_sha256

MIN_ENERGY = 1e-12


def alignment_per_norm(row):
    energy = row['edge_energy']
    return row['alignment']/sqrt(energy) if energy > MIN_ENERGY else 0.


def train_magnitude(rows):
    live = [row for row in rows if row['edge_energy'] > MIN_ENERGY]
    magnitude = max(0.,fsum(alignment_per_norm(row) for row in live) / len(live)) if live else 0.
    return magnitude,len(live)


def equal_energy_loss(inventory_loss, terms, magnitude):
    if terms['edge_energy'] <= MIN_ENERGY:
        return inventory_loss
    return inventory_loss-2*magnitude*alignment_per_norm(terms)+magnitude**2


def run(intervention, scalar, out):
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__,out/'source.py')
    prior = read(intervention/'verification.json')['checks']
    train_path = scalar/'train_edge_terms.json'
    assert image_sha256(train_path)==read(scalar/'verification.json')['train_edge_terms_sha256']
    train=read(train_path)
    magnitude,n_train=train_magnitude(train)
    fit = {'magnitude':magnitude,'train_nonzero_updates':n_train,'train_attempts':len(train),
           'train_terms_sha256':image_sha256(train_path),'energy_floor':MIN_ENERGY}
    summary = {'fit':fit}
    for wire in ('canonical','fixed_node_wire'):
        summary[wire] = {}
        for panel in ('reference','joint','verified'):
            key=f'{wire}_{panel}_errors.json'
            data=intervention/key
            assert image_sha256(data)==prior[key]['sha256']
            original=read(data)
            wrong='foil' if panel=='verified' else 'reversed'
            equal = [r for r in original if r['changed'] and all(
                     r['edge_updates'][k]['edge_energy']>MIN_ENERGY for k in ('graph',wrong))]
            rows=[]
            for r in original:
                scores={k:equal_energy_loss(r['bag'],v,magnitude) for k,v in r['edge_updates'].items()}
                rows.append({k:r[k] for k in ('bag','base','id','family','valid','changed')} | scores)
            result=result_for(rows)
            result['correct_beats_both']=sum(r['graph']+1e-8<min(r['bag'],r[wrong]) for r in rows)
            result['nonzero_different_binding_pairs']=len(equal)
            result['strict_direction_rank_among_equal_energy_pairs']=[
                sum(sign*(alignment_per_norm(r['edge_updates']['graph'])-
                          alignment_per_norm(r['edge_updates'][wrong]))>1e-8 for r in equal)
                for sign in (1,-1)]
            summary[wire][panel]=result
            atomic_json(out/key,rows)
    atomic_json(out/'summary.json',summary)
    atomic_json(out/'protocol.json',{'scope':'A single TRAIN-fitted L2 magnitude replaces each nonzero full or wrong '
        'edge update magnitude, with frozen decoder directions and one unchanged inventory prediction. In the '
        'normalized metric, candidates with nonzero updates spend exactly the same edge energy. The fit has no '
        'held data, and neither the graph vocabulary nor activation target is changed.',
        'held_rows':{k:v['sha256'] for k,v in prior.items()},'fit':fit})


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ('intervention','scalar','out'):
        parser.add_argument(name,type=Path)
    run(**vars(parser.parse_args()))
