"""Logistic Regression and Histogram Gradient Boosting.

Run from the repository root after steps 01-04 of preprocessing:
    python src/05_train_LR_GB.py

This runs grouped 5-fold baseline CV, training-only hyperparameter search,
then evaluates the two selected models once on the shared held-out CID split.
Results go to results/lr_gb_reproduced by default so committed outputs are kept.
This is not nested CV; see 05_train_RF_SVM.py and 06_split_regimes.py for that.
"""
import argparse
import importlib
import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (RocCurveDisplay, PrecisionRecallDisplay, roc_auc_score,
                             average_precision_score, precision_score, recall_score,
                             f1_score)
from sklearn.model_selection import (GroupShuffleSplit, StratifiedGroupKFold,
                                     RandomizedSearchCV)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder


def load_project_data(folder, threshold):
    # Reuse the shared loader so feature definitions stay identical across models.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    b = importlib.import_module('05_train_RF_SVM')
    return b.load_data(folder, threshold)


def make_pipeline(kind, fp_cols, desc_cols, seed):
    descriptor = Pipeline([
        ('imputer', SimpleImputer(strategy='median', keep_empty_features=True)),
        ('scaler', StandardScaler()),
    ])
    prep = ColumnTransformer([
        ('fp', SimpleImputer(strategy='most_frequent', keep_empty_features=True), fp_cols),
        ('desc', descriptor, desc_cols),
        ('strain', OneHotEncoder(handle_unknown='ignore', sparse_output=False), ['strain_col']),
    ])
    if kind == 'logistic_regression':
        model = LogisticRegression(C=1.0, class_weight='balanced', max_iter=3000,
                                   solver='lbfgs', random_state=seed)
        space = {'model__C': [0.001, 0.01, 0.1, 1, 10, 100],
                 'model__class_weight': [None, 'balanced']}
        trials = 12
    else:
        model = HistGradientBoostingClassifier(max_iter=100, learning_rate=0.1,
                                              max_leaf_nodes=31, random_state=seed)
        space = {'model__learning_rate': [0.03, 0.05, 0.1],
                 'model__max_iter': [100, 200],
                 'model__max_leaf_nodes': [15, 31],
                 'model__l2_regularization': [0.0, 1.0]}
        trials = 8
    return Pipeline([('prep', prep), ('model', model)]), space, trials


def get_shared_split(path, groups, seed):
    groups = np.asarray(groups).astype(str)
    if path.exists():
        split = pd.read_csv(path, dtype={'cid': str, 'partition': str})
        if set(split.columns) < {'cid', 'partition'}:
            raise ValueError('cid_split.csv must contain cid and partition columns.')
        if split.cid.duplicated().any() or set(split.cid) != set(groups):
            raise ValueError('Shared split CID values do not match the dataset.')
        if set(split.partition) != {'train', 'test'}:
            raise ValueError('Expected train/test partitions.')
    else:
        unique = np.unique(groups)
        _, test_indices = next(GroupShuffleSplit(n_splits=1, test_size=.2,
                               random_state=seed).split(unique, groups=unique))
        split = pd.DataFrame({'cid': unique, 'partition': np.where(
            np.isin(np.arange(len(unique)), test_indices), 'test', 'train')})
        path.parent.mkdir(parents=True, exist_ok=True)
        split.to_csv(path, index=False)
    assignment = dict(zip(split.cid, split.partition))
    train = np.array([assignment[g] == 'train' for g in groups])
    test = ~train
    assert set(groups[train]).isdisjoint(set(groups[test]))
    assert train.sum() + test.sum() == len(groups)
    return train, test


def evaluate(y, probabilities, predictions):
    return {'AUROC': roc_auc_score(y, probabilities),
            'AUPRC': average_precision_score(y, probabilities),
            'Precision': precision_score(y, predictions, zero_division=0),
            'Recall': recall_score(y, predictions, zero_division=0),
            'F1': f1_score(y, predictions, zero_division=0)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data/processed'))
    parser.add_argument('--split', type=Path, default=Path('results/cid_split.csv'))
    parser.add_argument('--out', type=Path, default=Path('results/lr_gb_reproduced'))
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--threshold', type=float, default=.01)
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        parser.error('Output folder is not empty; choose a new --out folder.')

    X, y, groups, pairs, fp_cols, desc_cols = load_project_data(args.data, args.threshold)
    groups = np.asarray(groups).astype(str)
    train, test = get_shared_split(args.split, groups, args.seed)
    Xt, yt, gt = X.loc[train].reset_index(drop=True), y[train], groups[train]
    Xtest, ytest = X.loc[test].reset_index(drop=True), y[test]
    args.out.mkdir(parents=True, exist_ok=True)
    test_rows = []
    models = {}

    for kind, title, stem in [
        ('logistic_regression', 'Logistic Regression', 'logistic_regression'),
        ('gradient_boosting', 'Gradient Boosting', 'gradient_boosting'),
    ]:
        print(f'\n{title}: baseline grouped 5-fold CV', flush=True)
        pipeline, space, trials = make_pipeline(kind, fp_cols, desc_cols, args.seed)
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=args.seed)
        folds = list(cv.split(Xt, yt, gt))
        baseline = []
        for fold, (tr, val) in enumerate(folds, 1):
            assert set(gt[tr]).isdisjoint(set(gt[val]))
            if len(np.unique(yt[val])) < 2:
                raise ValueError(f'Fold {fold} has only one class; cannot score AUROC.')
            m = clone(pipeline).fit(Xt.iloc[tr], yt[tr])
            probs = m.predict_proba(Xt.iloc[val])[:, 1]
            baseline.append({'fold': fold, **evaluate(yt[val], probs, (probs >= .5).astype(int))})
            print(f'  fold {fold}: AUROC={baseline[-1]["AUROC"]:.4f}, '
                  f'AUPRC={baseline[-1]["AUPRC"]:.4f}', flush=True)
        pd.DataFrame(baseline).to_csv(args.out / f'{stem}_baseline_cv.csv', index=False)

        print(f'{title}: hyperparameter tuning', flush=True)
        search = RandomizedSearchCV(
            estimator=pipeline, param_distributions=space, n_iter=trials,
            scoring='average_precision', cv=cv, refit=True, n_jobs=1,
            random_state=args.seed, error_score='raise', verbose=1)
        search.fit(Xt, yt, groups=gt)
        pd.DataFrame(search.cv_results_).to_csv(args.out / f'{stem}_tuning.csv', index=False)
        best_model = search.best_estimator_
        joblib.dump(best_model, args.out / f'{stem}_best.joblib')
        models[title] = best_model
        print(f'{title}: best CV AP={search.best_score_:.4f}; params={search.best_params_}')
        probs = best_model.predict_proba(Xtest)[:, 1]
        test_rows.append({'Model': title, **evaluate(ytest, probs, (probs >= .5).astype(int))})

    pd.DataFrame(test_rows).to_csv(args.out / 'lr_gb_test_results.csv', index=False)
    print('\nIndependent test results:')
    print(pd.DataFrame(test_rows).round(4).to_string(index=False))
    print('Test prevalence:', float(ytest.mean()))

    fig, ax = plt.subplots(figsize=(7, 5))
    for name, model in models.items():
        RocCurveDisplay.from_estimator(model, Xtest, ytest, ax=ax, name=name)
    ax.set_title('ROC Curves on Held-out Drugs')
    fig.tight_layout()
    fig.savefig(args.out / 'roc_curves.png', dpi=300, bbox_inches='tight')
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    for name, model in models.items():
        PrecisionRecallDisplay.from_estimator(model, Xtest, ytest, ax=ax, name=name)
    ax.axhline(ytest.mean(), linestyle='--', color='gray', label='Positive class prevalence')
    ax.legend()
    ax.set_title('Precision-Recall Curves on Held-out Drugs')
    fig.tight_layout()
    fig.savefig(args.out / 'pr_curves.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    (args.out / 'run_settings.json').write_text(json.dumps({
        'seed': args.seed, 'threshold': args.threshold, 'train_pairs': int(train.sum()),
        'test_pairs': int(test.sum()), 'train_cids': len(set(gt)),
        'test_cids': len(set(groups[test])), 'method': 'Grouped baseline CV and train-only tuning; not nested CV.'
    }, indent=2), encoding='utf-8')
    print('Saved outputs in', args.out)


if __name__ == '__main__':
    main()
