"""Matched four-model tuning on fixed CID groups; resumable at each fitted fold.

Tune uses training data only. Compare requires all four searches to be complete.
CV scores select parameters and are not unbiased nested-CV performance estimates.
"""
import argparse
import hashlib
import json
import os
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_score,
                             recall_score, f1_score, roc_curve, precision_recall_curve)
from sklearn.model_selection import ParameterSampler, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits
from project_features import load_data

MODELS = ('logistic_regression', 'gradient_boosting', 'random_forest', 'svm')
TITLES = ('Logistic Regression', 'Histogram Gradient Boosting', 'Random Forest', 'RBF SVM')


def write_json(path, data):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(kind, fp_cols, desc_cols, seed):
    desc = Pipeline([('imputer', SimpleImputer(strategy='median', keep_empty_features=True)),
                     ('scaler', StandardScaler())])
    prep = ColumnTransformer([
        ('fp', SimpleImputer(strategy='most_frequent', keep_empty_features=True), fp_cols),
        ('desc', desc, desc_cols),
        ('strain', OneHotEncoder(handle_unknown='ignore', sparse_output=False), ['strain_col'])])
    if kind == 'logistic_regression':
        estimator = LogisticRegression(solver='lbfgs', max_iter=6000, random_state=seed)
        # The old finite grid had only 12 candidates. Expand C before matching
        # the 20-candidate budget; never count duplicate settings as extra trials.
        space = {'model__C': np.logspace(-4, 2, 21).tolist(),
                 'model__class_weight': [None, 'balanced']}
    elif kind == 'gradient_boosting':
        estimator = HistGradientBoostingClassifier(random_state=seed, early_stopping=False)
        space = {'model__learning_rate': [0.03, 0.05, 0.1],
                 'model__max_iter': [100, 200], 'model__max_leaf_nodes': [15, 31],
                 'model__l2_regularization': [0.0, 1.0]}
    elif kind == 'random_forest':
        estimator = RandomForestClassifier(random_state=seed, n_jobs=1)
        space = {'model__n_estimators': [200, 400, 600],
                 'model__max_depth': [None, 10, 20, 40],
                 'model__min_samples_leaf': [1, 2, 5, 10],
                 'model__max_features': ['sqrt', 0.1, 0.3],
                 'model__class_weight': [None, 'balanced']}
    else:
        estimator = SVC(kernel='rbf', cache_size=512)
        space = {'model__C': [0.01, 0.1, 1, 10, 100],
                 'model__gamma': ['scale', 0.0001, 0.001, 0.01, 0.1],
                 'model__class_weight': [None, 'balanced']}
    return Pipeline([('prep', prep), ('model', estimator)]), space


def ranking_score(model, X):
    return model.decision_function(X) if hasattr(model, 'decision_function') else model.predict_proba(X)[:, 1]


def evaluate(y, score, pred):
    return {'n_pairs': len(y), 'positive_rate': float(np.mean(y)),
            'AUPRC_AP': float(average_precision_score(y, score)),
            'AUROC': float(roc_auc_score(y, score)) if len(np.unique(y)) == 2 else None,
            'Precision': float(precision_score(y, pred, zero_division=0)),
            'Recall': float(recall_score(y, pred, zero_division=0)),
            'F1': float(f1_score(y, pred, zero_division=0))}


def get_split(path, groups):
    split = pd.read_csv(path, dtype=str)
    if not {'cid', 'partition'} <= set(split.columns):
        raise ValueError('Split requires cid and partition columns.')
    if split.cid.isna().any() or split.cid.duplicated().any() or set(split.cid) != set(groups):
        raise ValueError('Split must contain exactly one row for every observed CID.')
    if set(split.partition) != {'train', 'test'}:
        raise ValueError('Split partitions must be train and test.')
    mapping = dict(zip(split.cid, split.partition))
    train = np.flatnonzero([mapping[g] == 'train' for g in groups])
    test = np.flatnonzero([mapping[g] == 'test' for g in groups])
    if set(groups[train]) & set(groups[test]):
        raise ValueError('CID leakage.')
    return split, train, test


def get_folds(X, y, groups, seed, supplied=None):
    if supplied is not None:
        df = pd.read_csv(supplied, dtype={'cid': str})
        if not {'cid', 'outer_fold'} <= set(df.columns):
            raise ValueError('Existing fold file needs cid and outer_fold columns.')
        if df.cid.duplicated().any() or set(df.cid) != set(groups):
            raise ValueError('Fold CID set does not match the training CIDs.')
        if set(df.outer_fold) != {1, 2, 3, 4, 5}:
            raise ValueError('Expected fold numbers 1..5.')
        mapping = dict(zip(df.cid, df.outer_fold))
        assignment = np.array([mapping[g] for g in groups])
        folds = [(np.flatnonzero(assignment != f), np.flatnonzero(assignment == f)) for f in range(1, 6)]
    else:
        folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed).split(X, y, groups))
    for tr, va in folds:
        if set(groups[tr]) & set(groups[va]) or len(np.unique(y[tr])) != 2 or len(np.unique(y[va])) != 2:
            raise ValueError('Every fold must be CID-disjoint and contain both classes.')
    table = pd.DataFrame({'cid': groups, 'outer_fold': -1})
    for f, (_, va) in enumerate(folds, 1):
        table.loc[va, 'outer_fold'] = f
    return folds, table.drop_duplicates().sort_values('cid').reset_index(drop=True)


def fit_checked(model, X, y, threads):
    # A failed/nonconverged fit must not silently count as a valid candidate.
    with threadpool_limits(limits=threads), warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        return model.fit(X, y)


def search(kind, template, candidates, X, y, folds, root, threads):
    folder = root / kind
    folder.mkdir(exist_ok=True)
    records = []
    for c, params in enumerate(candidates, 1):
        for f, (tr, va) in enumerate(folds, 1):
            checkpoint = folder / f'candidate_{c:02d}_fold_{f}.json'
            if checkpoint.exists():
                row = json.loads(checkpoint.read_text())
                print(f'{kind} candidate {c}/{len(candidates)}, fold {f}/5: reused', flush=True)
            else:
                print(f'{kind} candidate {c}/{len(candidates)}, fold {f}/5: fitting ({len(tr)} pairs)', flush=True)
                start = time.perf_counter()
                model = fit_checked(clone(template).set_params(**params), X.iloc[tr], y[tr], threads)
                row = {'candidate': c, 'fold': f, 'params': params,
                       **evaluate(y[va], ranking_score(model, X.iloc[va]), model.predict(X.iloc[va])),
                       'elapsed_seconds': time.perf_counter() - start}
                write_json(checkpoint, row)
                print(f'  done in {row["elapsed_seconds"]:.1f}s; AP={row["AUPRC_AP"]:.4f}', flush=True)
            records.append(row)
    df = pd.DataFrame(records)
    df.to_csv(folder / 'cv_fit_records.csv', index=False)
    table = df.groupby('candidate').agg(mean_cv_AP=('AUPRC_AP', 'mean'),
                std_cv_AP=('AUPRC_AP', lambda v: v.std(ddof=0)),
                mean_cv_AUROC=('AUROC', 'mean'), elapsed_seconds=('elapsed_seconds', 'sum')).reset_index()
    table['params'] = [json.dumps(candidates[int(c)-1], sort_keys=True) for c in table.candidate]
    table = table.sort_values(['mean_cv_AP', 'candidate'], ascending=[False, True])
    table.to_csv(folder / 'tuning_summary.csv', index=False)
    best = table.iloc[0]
    params = candidates[int(best.candidate)-1]
    selected = {'model': kind, 'candidates_completed': len(candidates),
                'cv_fits_completed': len(df), 'mean_selection_cv_AP': float(best.mean_cv_AP),
                'std_selection_cv_AP': float(best.std_cv_AP), 'params': params}
    # Refit is resumable too, but model file only becomes visible on success.
    model_path = folder / 'best_model.joblib'
    if not model_path.exists():
        print(f'{kind}: refitting selected candidate on all training pairs', flush=True)
        start = time.perf_counter()
        fitted = fit_checked(clone(template).set_params(**params), X, y, threads)
        temp = folder / 'best_model.tmp'
        joblib.dump(fitted, temp)
        temp.replace(model_path)
        write_json(folder / 'refit_runtime.json', {'elapsed_seconds': time.perf_counter()-start})
    write_json(folder / 'selected.json', selected)
    return selected


def compare(args, X, y, pairs, groups, test, plan):
    selected = []
    for kind in MODELS:
        path = args.out / kind / 'selected.json'
        if not path.exists() or not (args.out / kind / 'best_model.joblib').exists():
            raise ValueError(f'{kind} is not complete. Finish tuning all four models first.')
        item = json.loads(path.read_text())
        if item['cv_fits_completed'] != args.trials * 5 or item['candidates_completed'] != args.trials:
            raise ValueError('Unequal or incomplete tuning budgets.')
        selected.append(item)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out = args.out / 'comparison'
    out.mkdir(exist_ok=True)
    rows, predictions = [], []
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for kind, title in zip(MODELS, TITLES):
        model = joblib.load(args.out / kind / 'best_model.joblib')
        with threadpool_limits(limits=args.threads):
            score, pred = ranking_score(model, X.iloc[test]), model.predict(X.iloc[test])
        values = evaluate(y[test], score, pred)
        rows.append({'Model': title, 'partition': 'test', **values})
        if 'Gram stain' in pairs:
            gram = pairs.iloc[test]['Gram stain'].fillna('unknown').astype(str).to_numpy()
            for label in np.unique(gram):
                mask = gram == label
                rows.append({'Model': title, 'partition': f'Gram={label}',
                             **evaluate(y[test][mask], score[mask], pred[mask])})
        frame = pairs.iloc[test][['prestwick_ID', 'strain_col']].copy()
        frame['cid'], frame['label'], frame['model'] = groups[test], y[test], kind
        frame['score'], frame['prediction'] = score, pred
        predictions.append(frame)
        fpr, tpr, _ = roc_curve(y[test], score)
        precision, recall, _ = precision_recall_curve(y[test], score)
        axes[0].plot(fpr, tpr, label=f'{title} ({values["AUROC"]:.3f})')
        axes[1].plot(recall, precision, label=f'{title} ({values["AUPRC_AP"]:.3f})')
    rows.append({'Model': 'Always-negative baseline', 'partition': 'test',
                 **evaluate(y[test], np.zeros(len(test)), np.zeros(len(test), dtype=int))})
    pd.DataFrame(rows).to_csv(out / 'test_metrics.csv', index=False)
    pd.concat(predictions).to_csv(out / 'test_predictions.csv', index=False)
    pd.DataFrame([{k:v for k,v in row.items() if k != 'params'} for row in selected]).to_csv(
        out / 'selection_cv_summary.csv', index=False)
    axes[0].plot([0,1], [0,1], '--', color='gray')
    axes[1].axhline(y[test].mean(), linestyle='--', color='gray', label='Test prevalence')
    axes[0].set(xlabel='False positive rate', ylabel='True positive rate', title='ROC (legend: AUROC)')
    axes[1].set(xlabel='Recall', ylabel='Precision', title='Precision-recall (legend: AP)')
    for ax in axes:
        ax.set(xlim=(0,1), ylim=(0,1.02))
        ax.legend(fontsize=8, loc='lower left' if ax == axes[1] else 'lower right')
    fig.suptitle('Matched tuning: held-out CIDs (previously inspected test set)')
    fig.tight_layout()
    fig.savefig(out / 'four_model_curves.png', dpi=180)
    plt.close(fig)
    pd.DataFrame(rows).query("partition == 'test'").to_csv(out / 'model_comparison.csv', index=False)
    write_json(out / 'evaluation_record.json', {'plan_sha256': digest(args.out/'plan.json'),
        'limitation': 'Test set was inspected during the earlier project stage. This is an exploratory comparison, not fresh blind validation.',
        'selection_cv': 'Non-nested tuning scores; optimistic for performance estimation.',
        'thresholds': 'RF/LR/GB default probability 0.5; SVM decision margin 0; not tuned on test.'})
    print(pd.DataFrame(rows).query("partition == 'test'").to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data/processed'))
    parser.add_argument('--split', type=Path, default=Path('results/cid_split.csv'))
    parser.add_argument('--folds', type=Path, help='Optional old CID fold CSV (cid,outer_fold).')
    parser.add_argument('--out', type=Path, default=Path('results/matched_tuning'))
    parser.add_argument('--stage', choices=['tune','compare'], default='tune')
    parser.add_argument('--models', nargs='+', choices=MODELS, default=list(MODELS))
    parser.add_argument('--trials', type=int, default=20)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--label-threshold', type=float, default=.01)
    parser.add_argument('--threads', type=int, default=1)
    args = parser.parse_args()
    if not 1 <= args.trials <= 24 or args.threads < 1 or not 0 < args.label_threshold < 1:
        parser.error('Use 1..24 trials, positive threads, and a threshold in (0,1).')
    if not args.split.exists():
        parser.error('Existing CID split is required; do not silently create a different test set.')
    X, y, groups, pairs, fp, desc = load_data(args.data, args.label_threshold)
    split, train, test = get_split(args.split, groups)
    if len(np.unique(y[train])) != 2:
        raise ValueError('Training partition needs both classes.')
    Xt, yt, gt = X.iloc[train].reset_index(drop=True), y[train], groups[train]
    folds, fold_table = get_folds(Xt, yt, gt, args.seed, args.folds)
    all_models = {name: build(name, fp, desc, args.seed) for name in MODELS}
    candidates = {name: list(ParameterSampler(space, n_iter=args.trials, random_state=args.seed))
                  for name, (_, space) in all_models.items()}
    plan = {'protocol': 'Shared training-only grouped 5-fold parameter selection; fixed held-out CID comparison; not nested CV',
            'trials_per_model': args.trials, 'seed': args.seed, 'label_threshold': args.label_threshold,
            'threads': args.threads, 'candidates': candidates,
            'sklearn_version': sklearn.__version__, 'numpy_version': np.__version__, 'pandas_version': pd.__version__,
            'input_sha256': {n: digest(args.data/n) for n in ('drugs.pkl','pairs.pkl','fp.npy','desc.npy','desc_names.pkl')},
            'split_sha256': digest(args.split),
            'folds_sha256': hashlib.sha256(fold_table.to_csv(index=False).encode()).hexdigest(),
            'code_sha256': digest(Path(__file__)), 'loader_sha256': digest(Path(__file__).with_name('project_features.py')),
            'training_cids': len(set(gt)), 'test_cids': len(set(groups[test]))}
    args.out.mkdir(parents=True, exist_ok=True)
    # Exclusive run lock prevents two notebooks from writing the same checkpoints.
    lock = args.out / '.running.lock'
    try:
        handle = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise RuntimeError('Another run may be active. If it crashed, verify it stopped before deleting .running.lock.')
    os.close(handle)
    try:
        plan_path = args.out / 'plan.json'
        if plan_path.exists():
            if json.loads(plan_path.read_text()) != plan:
                raise ValueError('Inputs, code, budget, environment or folds changed. Use a new output folder.')
        else:
            if args.stage == 'compare':
                raise ValueError('No completed tuning plan exists.')
            write_json(plan_path, plan)
            split.to_csv(args.out/'cid_split.csv', index=False)
            fold_table.to_csv(args.out/'cv_folds.csv', index=False)
        if args.stage == 'compare':
            compare(args, X, y, pairs, groups, test, plan)
        else:
            print(f'Training pairs={len(train)}, test pairs={len(test)}; '
                  f'{args.trials} candidates x 5 folds + 1 refit per model.', flush=True)
            for kind in args.models:
                search(kind, all_models[kind][0], candidates[kind], Xt, yt, folds, args.out, args.threads)
            print('Requested tuning finished. Run --stage compare after all four models finish.', flush=True)
    finally:
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
