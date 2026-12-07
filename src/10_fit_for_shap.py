"""Fit the gradient boosting model on one split's training partition and save it.

09_shap_failure_analysis.py needs a fitted pipeline whose training partition matches the
split being explained. The committed gradient_boosting_best.joblib was fitted on the CID
split, so explaining the scaffold split requires refitting first.

    python src/10_fit_for_shap.py --split results/scaffold/cid_split.csv \
        --out results/scaffold/gradient_boosting_scaffold.joblib

Hyperparameters default to the same values 08_fdr_sweep.py uses, so the saved model is the
one behind that script's reported numbers for the same split. --early-stopping auto
reproduces 05_train_LR_GB.py instead, which is where the 0.883 CID figure comes from.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import joblib
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from project_features import load_data  # noqa: E402

spec = importlib.util.spec_from_file_location('matched_core', HERE / '06_matched_tuning.py')
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, default=Path('data/processed'))
    p.add_argument('--split', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--label-threshold', type=float, default=0.01)
    p.add_argument('--early-stopping', default='False', choices=['False', 'auto'])
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--threads', type=int, default=1)
    args = p.parse_args()
    if args.out.exists():
        p.error(f'{args.out} already exists; choose a new --out.')

    params = {'model__learning_rate': 0.1, 'model__max_iter': 200,
              'model__max_leaf_nodes': 31, 'model__l2_regularization': 0.0}
    early_stopping = False if args.early_stopping == 'False' else 'auto'

    X, y, groups, _, fp, desc = load_data(args.data, args.label_threshold)
    _, train, test = core.get_split(args.split, groups)
    model, _ = core.build('gradient_boosting', fp, desc, args.seed)
    model.set_params(**params, model__early_stopping=early_stopping)

    print(f'fitting on {len(train)} pairs, holding out {len(test)}', flush=True)
    with threadpool_limits(limits=args.threads):
        core.fit_checked(model, X.iloc[train], y[train], args.threads)
        score = core.ranking_score(model, X.iloc[test])
        pred = model.predict(X.iloc[test])
    metrics = core.evaluate(y[test], score, pred)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.out)
    record = {'split': str(args.split), 'split_sha256': core.digest(args.split),
              'label_threshold': args.label_threshold, 'seed': args.seed,
              'params': params, 'early_stopping': args.early_stopping,
              'n_train_pairs': len(train), 'n_test_pairs': len(test),
              'test_metrics': metrics}
    args.out.with_suffix('.json').write_text(json.dumps(record, indent=2))
    print(json.dumps(metrics, indent=2))
    print(f'saved {args.out}', flush=True)


if __name__ == '__main__':
    main()
