"""Compare spatial residuals on render families with seen and unseen graph compositions."""
from experiments.calibrate_relational_target import OUTPUT, SOURCE
from experiments.prepare_relational_compositions import DESTINATION, cache_features, make_manifest
from experiments.train_relational_residual import run


if __name__ == '__main__':
    manifest = make_manifest()
    cache_features(manifest)
    splits = manifest['splits']
    run(splits['train'], {name: splits[name] for name in ('seen_codes', 'unseen_codes')},
        DESTINATION, OUTPUT/'compositional_native_residual', checkpoint=SOURCE/'supervised_initialization.pt',
        epochs=3, baseline='train_bag_means')
