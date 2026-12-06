"""Fast exploratory comparison: 100 sampled training CIDs, 2 candidates, 5 folds.

Place beside 06_matched_tuning.py and project_features.py. Original test CIDs
are retained. This is NOT the full-data matched-20 experiment.
"""
import argparse
import hashlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=Path('data/processed'))
    p.add_argument('--split', type=Path, default=Path('results/cid_split.csv'))
    p.add_argument('--out', type=Path, default=Path('results/fast_matched'))
    p.add_argument('--train-cids', type=int, default=100)
    args = p.parse_args()
    if args.train_cids < 30:
        p.error('Use at least 30 training CIDs.')
    script = Path(__file__).resolve()
    parent = script.parent
    sys.path.insert(0, str(parent))
    spec = importlib.util.spec_from_file_location('matched_fast_core', parent/'06_matched_tuning.py')
    core = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(core)
    split = pd.read_csv(args.split, dtype=str)
    train_pool = sorted(split.loc[split.partition == 'train', 'cid'])
    chosen = np.random.default_rng(42).choice(train_pool, size=min(args.train_cids,len(train_pool)), replace=False)
    subset = split[(split.partition == 'test') | split.cid.isin(chosen)].copy()
    inputs = args.out / 'fast_inputs'
    inputs.mkdir(parents=True, exist_ok=True)
    source_names = ('drugs.pkl','pairs.pkl','fp.npy','desc.npy','desc_names.pkl')
    manifest = {'mode':'exploratory reduced-training-data matched-2, NOT full-data matched-20',
                'training_cids': len(chosen), 'test_cids': int((subset.partition=='test').sum()),
                'seed':42, 'source_hashes':{n:core.digest(args.data/n) for n in source_names},
                'split_hash':core.digest(args.split), 'fast_script_hash':core.digest(script)}
    manifest_path = inputs/'manifest.json'
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != manifest:
            raise ValueError('Fast experiment changed. Choose a new --out folder.')
    else:
        drugs = pd.read_pickle(args.data/'drugs.pkl')
        pairs = pd.read_pickle(args.data/'pairs.pkl')
        ids = set(drugs.loc[drugs.cid.astype(str).isin(set(subset.cid)), 'prestwick_ID'])
        pairs[pairs.prestwick_ID.isin(ids)].to_pickle(inputs/'pairs.pkl')
        for n in source_names:
            if n != 'pairs.pkl':
                shutil.copy2(args.data/n, inputs/n)
        subset.to_csv(inputs/'cid_split.csv', index=False)
        core.write_json(manifest_path, manifest)

    original_build = core.build
    def fast_build(kind, fp, desc, seed):
        model, _ = original_build(kind, fp, desc, seed)
        if kind == 'logistic_regression':
            space = {'model__C':[0.01,0.1], 'model__class_weight':[None]}
        elif kind == 'gradient_boosting':
            space = {'model__learning_rate':[0.05,0.1], 'model__max_iter':[50],
                     'model__max_leaf_nodes':[15], 'model__l2_regularization':[1.0]}
        elif kind == 'random_forest':
            space = {'model__n_estimators':[50], 'model__max_depth':[15],
                     'model__max_features':['sqrt'], 'model__min_samples_leaf':[3],
                     'model__class_weight':[None,'balanced']}
        else:
            space = {'model__C':[0.1,1.0], 'model__gamma':['scale'],
                     'model__class_weight':['balanced']}
        return model, space
    core.build = fast_build
    print(f'FAST EXPLORATORY RUN: {len(chosen)} training CIDs, original test CIDs, '
          '2 settings x 5 folds per model. Not the full-data matched-20 result.', flush=True)
    base = [str(parent/'06_matched_tuning.py'), '--data',str(inputs),
            '--split',str(inputs/'cid_split.csv'), '--out',str(args.out/'experiment'),
            '--trials','2','--threads','1']
    previous = sys.argv
    try:
        for stage in ('tune','compare'):
            sys.argv = base + ['--stage',stage]
            core.main()
    finally:
        sys.argv = previous
    (args.out/'README.txt').write_text(
        'FAST EXPLORATORY RESULTS ONLY\n'
        f'Training: {len(chosen)} randomly sampled training CIDs, seed 42.\n'
        'Test: unchanged CID test partition. Tuning: 2 settings x 5 folds per model.\n'
        'RF tree count and GB iteration count are reduced for speed.\n'
        'Do not merge these scores with full-data matched-20 scores.\n'
        'Results: experiment/comparison/. The original long run remains separate.\n')
    print('DONE: '+str(args.out/'experiment/comparison'), flush=True)


if __name__ == '__main__':
    main()
