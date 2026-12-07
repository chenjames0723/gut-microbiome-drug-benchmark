"""Regression on the continuous growth AUC, and the replicate noise floor.

The proposal offers the measured growth AUC as a regression target beside the binary hit
calls, and asks that model error be compared against the noise set by replicate variance.
This fits the same features and the same split to the continuous value, scores it against a
mean-predictor baseline, and reports the median replicate spread for the same pairs so the
two are on one scale. It also ranks the held-out pairs by predicted inhibition and scores
that ranking against the published hit calls, so the regression route can be compared with
the classifier on identical test drugs.

    python src/13_regression_auc.py --split results/scaffold/cid_split.csv --out results/regression_scaffold
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import average_precision_score, mean_absolute_error, r2_score, roc_auc_score
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from project_features import load_data  # noqa: E402

spec = importlib.util.spec_from_file_location('matched_core', HERE / '06_matched_tuning.py')
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)


def replicate_table(path):
    raw = pd.read_csv(path, sep='\t', usecols=['NT_code', 'prestwick_ID', 'normAUC'])
    raw = raw[raw.prestwick_ID != 'CONTROL']
    raw['normAUC'] = pd.to_numeric(raw.normAUC, errors='coerce')
    raw = raw.dropna(subset=['normAUC'])
    grouped = raw.groupby(['NT_code', 'prestwick_ID']).normAUC
    return pd.DataFrame({'auc': grouped.median(), 'auc_sd': grouped.std(),
                         'n_replicates': grouped.size()}).reset_index()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, default=Path('data/processed'))
    p.add_argument('--aucs', type=Path, default=Path('data/raw/aucs.tsv'))
    p.add_argument('--split', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--label-threshold', type=float, default=0.01)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--threads', type=int, default=4)
    args = p.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        p.error(f'{args.out} is not empty; choose a new --out.')

    X, y, groups, pairs, fp, desc = load_data(args.data, args.label_threshold)
    reps = replicate_table(args.aucs)
    key = pairs[['NT', 'prestwick_ID']].rename(columns={'NT': 'NT_code'})
    joined = key.merge(reps, on=['NT_code', 'prestwick_ID'], how='left')
    if len(joined) != len(pairs):
        raise ValueError('Join changed the row count; the AUC table has duplicate keys.')
    target = joined.auc.to_numpy()
    usable = np.flatnonzero(np.isfinite(target))
    dropped = len(target) - len(usable)
    print(f'{len(usable)} pairs carry a growth AUC; {dropped} of {len(target)} dropped as missing', flush=True)

    _, train_all, test_all = core.get_split(args.split, groups)
    train = np.intersect1d(train_all, usable)
    test = np.intersect1d(test_all, usable)

    classifier, _ = core.build('gradient_boosting', fp, desc, args.seed)
    prep = classifier.named_steps['prep']
    model = Pipeline([('prep', prep),
                      ('model', HistGradientBoostingRegressor(random_state=args.seed, early_stopping=False,
                                                              learning_rate=0.1, max_iter=200,
                                                              max_leaf_nodes=31, l2_regularization=0.0))])
    print(f'fitting on {len(train)} pairs, holding out {len(test)}', flush=True)
    with threadpool_limits(limits=args.threads):
        model.fit(X.iloc[train], target[train])
        pred = model.predict(X.iloc[test])

    truth = target[test]
    baseline = np.full_like(truth, target[train].mean())
    noise = joined.auc_sd.to_numpy()[test]
    noise = noise[np.isfinite(noise)]
    rho, rho_p = spearmanr(truth, pred)
    hits = y[test]
    metrics = {
        'n_train_pairs': int(len(train)), 'n_test_pairs': int(len(test)),
        'pairs_dropped_missing_auc': int(dropped),
        'target_mean_train': float(target[train].mean()), 'target_mean_test': float(truth.mean()),
        'R2': float(r2_score(truth, pred)), 'MAE': float(mean_absolute_error(truth, pred)),
        'spearman_rho': float(rho), 'spearman_p': float(rho_p),
        'baseline_R2': float(r2_score(truth, baseline)),
        'baseline_MAE': float(mean_absolute_error(truth, baseline)),
        'median_replicate_sd': float(np.median(noise)),
        'MAE_over_replicate_sd': float(mean_absolute_error(truth, pred) / np.median(noise)),
        'hit_rate_test': float(hits.mean()),
        'AUPRC_from_regression': float(average_precision_score(hits, -pred)),
        'AUROC_from_regression': float(roc_auc_score(hits, -pred)),
    }

    args.out.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.out / 'gradient_boosting_regressor.joblib')
    pd.DataFrame({'prestwick_ID': pairs.prestwick_ID.to_numpy()[test], 'NT': pairs.NT.to_numpy()[test],
                  'auc_observed': truth, 'auc_predicted': pred, 'hit': hits}).to_csv(
        args.out / 'test_predictions.csv', index=False)
    pd.DataFrame([metrics]).to_csv(args.out / 'regression_metrics.csv', index=False)
    (args.out / 'run_config.json').write_text(json.dumps(
        {'split': str(args.split), 'split_sha256': core.digest(args.split),
         'aucs': str(args.aucs), 'label_threshold': args.label_threshold, 'seed': args.seed,
         'params': {'learning_rate': 0.1, 'max_iter': 200, 'max_leaf_nodes': 31,
                    'l2_regularization': 0.0, 'early_stopping': False},
         'metrics': metrics}, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    main()
