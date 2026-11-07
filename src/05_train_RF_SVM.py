"""Person B: Random Forest and RBF SVM, grouped nested CV and held-out test.

Run from the repository root; see docs/PERSON_B.md. Input pickles must be trusted.
"""
import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (average_precision_score, roc_auc_score,
                             precision_score, recall_score, f1_score,
                             RocCurveDisplay, PrecisionRecallDisplay)
from sklearn.model_selection import (GroupShuffleSplit, StratifiedGroupKFold,
                                     RandomizedSearchCV)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC


def load_data(folder, threshold):
    drugs = pd.read_pickle(folder / 'drugs.pkl').reset_index(drop=True)
    pairs = pd.read_pickle(folder / 'pairs.pkl').reset_index(drop=True)
    fp, desc = np.load(folder / 'fp.npy'), np.load(folder / 'desc.npy')
    names = list(pd.read_pickle(folder / 'desc_names.pkl'))
    if drugs.prestwick_ID.duplicated().any() or drugs.cid.isna().any():
        raise ValueError('Drug IDs must be unique and CID must not be missing.')
    if fp.shape[0] != len(drugs) or desc.shape != (len(drugs), len(names)):
        raise ValueError('Feature arrays do not align with drugs.pkl / desc_names.pkl.')
    if pairs[['prestwick_ID', 'strain_col']].isna().any().any():
        raise ValueError('Missing drug or strain ID.')
    if pairs.duplicated(['prestwick_ID', 'strain_col']).any():
        raise ValueError('Duplicate drug-strain pairs; resolve before training.')
    p = pd.to_numeric(pairs.pval, errors='raise')
    if p.isna().any() or not p.between(0, 1).all():
        raise ValueError('pval must be finite and in [0, 1].')
    lookup = pd.Series(np.arange(len(drugs)), index=drugs.prestwick_ID)
    indices = pairs.prestwick_ID.map(lookup)
    if indices.isna().any():
        raise ValueError('Some pairs have no matching feature row.')
    indices = indices.to_numpy(dtype=int)
    fp_cols = [f'fp_{i}' for i in range(fp.shape[1])]
    desc_cols = [f'desc_{n}' for n in names]
    X = pd.DataFrame(np.column_stack([fp[indices], desc[indices]]),
                     columns=fp_cols + desc_cols).replace([np.inf, -np.inf], np.nan)
    X['strain_col'] = pairs.strain_col.astype(str)
    # CID connects duplicate Prestwick entries for the same chemical structure.
    groups = drugs.cid.map(str).to_numpy()[indices]
    y = (p.to_numpy() < threshold).astype(int)
    return X, y, groups, pairs, fp_cols, desc_cols


def checked_folds(X, y, groups, seed):
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    splits = list(cv.split(X, y, groups))
    for tr, va in splits:
        if set(groups[tr]) & set(groups[va]):
            raise ValueError('Group leakage.')
        if len(np.unique(y[tr])) != 2 or len(np.unique(y[va])) != 2:
            raise ValueError('Each CV partition needs both classes; not enough class diversity.')
    return splits


def pipeline_and_space(name, fp_cols, desc_cols, seed):
    desc_pipe = Pipeline([('impute', SimpleImputer(strategy='median', keep_empty_features=True)),
                          ('scale', StandardScaler())])
    prep = ColumnTransformer([
        ('fp', SimpleImputer(strategy='most_frequent', keep_empty_features=True), fp_cols),
        ('desc', desc_pipe, desc_cols),
        ('strain', OneHotEncoder(handle_unknown='ignore'), ['strain_col']),
    ])
    if name == 'random_forest':
        model = RandomForestClassifier(random_state=seed, n_jobs=1)
        space = {'model__n_estimators': [200, 400, 600],
                 'model__max_depth': [None, 10, 20, 40],
                 'model__min_samples_leaf': [1, 2, 5, 10],
                 'model__max_features': ['sqrt', 0.1, 0.3],
                 'model__class_weight': [None, 'balanced']}
    else:
        # decision_function is sufficient for AP and ROC AUC. Avoid SVC's
        # internal probability calibration, which does not use our CID groups.
        model = SVC(kernel='rbf', cache_size=512)
        space = {'model__C': [0.01, 0.1, 1, 10, 100],
                 'model__gamma': ['scale', 0.0001, 0.001, 0.01, 0.1],
                 'model__class_weight': [None, 'balanced']}
    return Pipeline([('prep', prep), ('model', model)]), space


def tune(name, X, y, groups, fp_cols, desc_cols, args, seed):
    model, space = pipeline_and_space(name, fp_cols, desc_cols, seed)
    search = RandomizedSearchCV(
        model, space, n_iter=args.trials, scoring={'ap': 'average_precision', 'roc': 'roc_auc'},
        refit='ap', cv=checked_folds(X, y, groups, seed), n_jobs=args.jobs,
        random_state=args.seed, error_score='raise', return_train_score=False)
    search.fit(X, y)
    return search


def scores(model, X):
    if hasattr(model, 'decision_function'):
        return model.decision_function(X)
    return model.predict_proba(X)[:, 1]


def metrics(y, score, pred):
    return {'n_pairs': int(len(y)), 'positive_rate': float(np.mean(y)),
            'auprc_ap': float(average_precision_score(y, score)),
            'auroc': float(roc_auc_score(y, score)) if len(np.unique(y)) == 2 else None,
            'precision': float(precision_score(y, pred, zero_division=0)),
            'recall': float(recall_score(y, pred, zero_division=0)),
            'f1': float(f1_score(y, pred, zero_division=0))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data/processed'))
    parser.add_argument('--out', type=Path, default=Path('results/person_b'))
    parser.add_argument('--split', type=Path, default=Path('results/cid_split.csv'))
    parser.add_argument('--label-threshold', type=float, default=0.01)
    parser.add_argument('--trials', type=int, default=20)
    parser.add_argument('--jobs', type=int, default=1)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if not 0 < args.label_threshold < 1 or not 1 <= args.trials <= 50:
        parser.error('label-threshold must be in (0,1); trials must be 1..50.')
    if args.out.exists() and any(args.out.iterdir()):
        parser.error('Output folder is not empty. Choose a new --out to preserve results.')
    X, y, groups, pairs, fp_cols, desc_cols = load_data(args.data, args.label_threshold)
    if args.split.exists():
        split = pd.read_csv(args.split, dtype=str)
        if not {'cid', 'partition'} <= set(split.columns):
            raise ValueError('Split must have cid and partition columns.')
        if split.cid.duplicated().any() or set(split.cid) != set(groups):
            raise ValueError('Split CID set does not exactly match this dataset.')
        if set(split.partition) != {'train', 'test'}:
            raise ValueError('Split partitions must be train/test.')
    else:
        unique = np.unique(groups)
        train_g, test_g = next(GroupShuffleSplit(n_splits=1, test_size=0.2,
                              random_state=args.seed).split(unique, groups=unique))
        split = pd.DataFrame({'cid': unique,
                              'partition': np.where(np.isin(np.arange(len(unique)), test_g),
                                                    'test', 'train')})
        args.split.parent.mkdir(parents=True, exist_ok=True)
        split.to_csv(args.split, index=False)
    assignment = dict(zip(split.cid, split.partition))
    train = np.flatnonzero([assignment[g] == 'train' for g in groups])
    test = np.flatnonzero([assignment[g] == 'test' for g in groups])
    if set(groups[train]) & set(groups[test]):
        raise ValueError('Train/test group leakage.')
    if len(np.unique(y[train])) != 2 or len(np.unique(y[test])) != 2:
        raise ValueError('Train and test must both have two classes. Do not pick a seed by test performance.')
    Xt, yt, gt = X.iloc[train].reset_index(drop=True), y[train], groups[train]
    folds = checked_folds(Xt, yt, gt, args.seed)
    # Validate all nested partitions before spending time fitting models.
    for fold, (tr, _) in enumerate(folds):
        checked_folds(Xt.iloc[tr], yt[tr], gt[tr], args.seed + fold + 1)
    args.out.mkdir(parents=True, exist_ok=True)
    split.to_csv(args.out / 'cid_split.csv', index=False)
    fold_table = pd.DataFrame({'cid': gt, 'outer_fold': -1})
    for fold, (_, va) in enumerate(folds):
        fold_table.loc[va, 'outer_fold'] = fold + 1
    fold_table.drop_duplicates().to_csv(args.out / 'cv_folds.csv', index=False)
    summary, cv_rows, predictions = [], [], []
    # Fit and select both models without consulting the held-out test metrics.
    fitted = {}
    for name in ('random_forest', 'svm'):
        for fold, (tr, va) in enumerate(folds):
            print(f'{name}: outer fold {fold + 1}/5', flush=True)
            search = tune(name, Xt.iloc[tr], yt[tr], gt[tr], fp_cols, desc_cols,
                          args, args.seed + fold + 1)
            m = metrics(yt[va], scores(search.best_estimator_, Xt.iloc[va]),
                        search.predict(Xt.iloc[va]))
            cv_rows.append({'model': name, 'fold': fold + 1, **m})
            pd.DataFrame(search.cv_results_).to_csv(args.out / f'{name}_fold{fold+1}_search.csv', index=False)
        print(f'{name}: final training-only search', flush=True)
        final = tune(name, Xt, yt, gt, fp_cols, desc_cols, args, args.seed)
        fitted[name] = final.best_estimator_
        pd.DataFrame(final.cv_results_).to_csv(args.out / f'{name}_final_search.csv', index=False)
        (args.out / f'{name}_params.json').write_text(json.dumps(final.best_params_, indent=2))
        joblib.dump(final.best_estimator_, args.out / f'{name}.joblib')
    for name, model in fitted.items():
        score, pred = scores(model, X.iloc[test]), model.predict(X.iloc[test])
        summary.append({'model': name, 'partition': 'test', **metrics(y[test], score, pred)})
        frame = pairs.iloc[test][['prestwick_ID', 'strain_col']].copy()
        frame['cid'], frame['label'] = groups[test], y[test]
        frame['model'], frame['score'], frame['prediction'] = name, score, pred
        predictions.append(frame)
        if 'Gram stain' in pairs:
            gram = pairs.iloc[test]['Gram stain'].fillna('unknown').astype(str).to_numpy()
            for group in np.unique(gram):
                mask = gram == group
                summary.append({'model': name, 'partition': f'test_Gram={group}',
                                **metrics(y[test][mask], score[mask], pred[mask])})
    # An always-negative baseline has constant ranking scores (AP = prevalence).
    summary.append({'model': 'always_negative', 'partition': 'test',
                    **metrics(y[test], np.zeros(len(test)), np.zeros(len(test), dtype=int))})
    pd.DataFrame(summary).to_csv(args.out / 'test_metrics.csv', index=False)
    pd.DataFrame(cv_rows).to_csv(args.out / 'nested_cv_metrics.csv', index=False)
    pd.concat(predictions).to_csv(args.out / 'test_predictions.csv', index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for frame in predictions:
        name = frame.model.iloc[0]
        RocCurveDisplay.from_predictions(frame.label, frame.score, name=name, ax=axes[0])
        PrecisionRecallDisplay.from_predictions(frame.label, frame.score, name=name, ax=axes[1])
    axes[0].plot([0, 1], [0, 1], '--', color='gray')
    axes[1].axhline(y[test].mean(), linestyle='--', color='gray', label='Prevalence')
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(args.out / 'test_curves.png', dpi=160)
    plt.close(fig)
    import sklearn
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
              [args.data / n for n in ('drugs.pkl', 'pairs.pkl', 'fp.npy', 'desc.npy', 'desc_names.pkl')]}
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update({'sklearn_version': sklearn.__version__, 'input_sha256': hashes,
                   'train_cids': len(set(gt)), 'test_cids': len(set(groups[test])),
                   'note': 'AUPRC reported as average precision (AP); thresholds fixed at RF probability 0.5 / SVM margin 0.'})
    (args.out / 'run_config.json').write_text(json.dumps(config, indent=2))
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == '__main__':
    main()
