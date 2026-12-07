"""Score the same models under three split regimes.

Usage: python src/06_split_regimes.py --regime grouped --out results/regime_grouped

Only the splitter changes between regimes. Features, models, tuning budget and
metrics are identical, so any difference in score is attributable to the split.

  random    ungrouped StratifiedKFold, the protocol published models use
  grouped   folds split on PubChem CID, so a test drug is unseen
  scaffold  folds split on Bemis-Murcko scaffold, so test chemistry is unseen

With --trials 0 every model runs at fixed defaults. With --trials N every model
gets the same N candidates in an inner 3-fold search, which is what makes the
model comparison fair.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (ExtraTreesClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import (RandomizedSearchCV, StratifiedGroupKFold,
                                     StratifiedKFold)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

REGIMES = ('random', 'grouped', 'scaffold')


def load_data(folder, threshold):
    drugs = pd.read_pickle(folder / 'drugs.pkl').reset_index(drop=True)
    pairs = pd.read_pickle(folder / 'pairs.pkl').reset_index(drop=True)
    fp, desc = np.load(folder / 'fp.npy'), np.load(folder / 'desc.npy')
    names = list(pd.read_pickle(folder / 'desc_names.pkl'))
    if drugs.prestwick_ID.duplicated().any() or drugs.cid.isna().any():
        raise ValueError('Drug IDs must be unique and CID must not be missing.')
    if fp.shape[0] != len(drugs) or desc.shape != (len(drugs), len(names)):
        raise ValueError('Feature arrays do not align with drugs.pkl / desc_names.pkl.')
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
    block = np.column_stack([fp[indices], desc[indices]]).astype(np.float32)
    X = pd.DataFrame(block, columns=fp_cols + desc_cols)
    X = X.replace([np.inf, -np.inf], np.nan)
    X['strain_col'] = pairs.strain_col.astype(str)

    y = (p.to_numpy() < threshold).astype(int)
    groups = {
        'grouped': drugs.cid.map(str).to_numpy()[indices],
        'scaffold': drugs.scaffold.map(str).to_numpy()[indices],
    }
    return X, y, groups, fp_cols, desc_cols


def folds_for(regime, X, y, groups, seed):
    if regime == 'random':
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        return list(cv.split(X, y)), None
    key = groups[regime]
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    splits = list(cv.split(X, y, key))
    for train, test in splits:
        if set(key[train]) & set(key[test]):
            raise ValueError(f'{regime} split leaked a group across folds.')
    return splits, key


def build(name, fp_cols, desc_cols, seed):
    desc_pipe = Pipeline([('impute', SimpleImputer(strategy='median', keep_empty_features=True)),
                          ('scale', StandardScaler())])
    prep = ColumnTransformer([
        ('fp', SimpleImputer(strategy='most_frequent', keep_empty_features=True), fp_cols),
        ('desc', desc_pipe, desc_cols),
        ('strain', OneHotEncoder(handle_unknown='ignore', sparse_output=False), ['strain_col']),
    ])
    if name == 'logistic_regression':
        model = LogisticRegression(C=1.0, class_weight='balanced', max_iter=3000,
                                   solver='lbfgs', random_state=seed)
        space = {'model__C': [0.001, 0.01, 0.1, 1, 10, 100],
                 'model__class_weight': [None, 'balanced']}
    elif name == 'random_forest':
        model = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=1)
        space = {'model__n_estimators': [200, 400],
                 'model__max_depth': [None, 20, 40],
                 'model__min_samples_leaf': [1, 2, 5],
                 'model__max_features': ['sqrt', 0.1]}
    elif name == 'extra_trees':
        model = ExtraTreesClassifier(n_estimators=200, random_state=seed, n_jobs=1)
        space = {'model__n_estimators': [200, 400],
                 'model__max_depth': [None, 20, 40],
                 'model__min_samples_leaf': [1, 2, 5],
                 'model__max_features': ['sqrt', 0.1]}
    elif name == 'gradient_boosting':
        model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1,
                                               max_leaf_nodes=31, random_state=seed)
        space = {'model__learning_rate': [0.03, 0.05, 0.1],
                 'model__max_iter': [100, 200],
                 'model__max_leaf_nodes': [15, 31],
                 'model__l2_regularization': [0.0, 1.0]}
    else:
        raise ValueError(f'Unknown model {name}')
    return Pipeline([('prep', prep), ('model', model)]), space


def score(y_true, prob):
    pred = (prob >= 0.5).astype(int)
    return {
        'auroc': roc_auc_score(y_true, prob),
        'auprc': average_precision_score(y_true, prob),
        'precision': precision_score(y_true, pred, zero_division=0),
        'recall': recall_score(y_true, pred, zero_division=0),
        'f1': f1_score(y_true, pred, zero_division=0),
        'positive_rate': float(y_true.mean()),
        'n_pairs': int(len(y_true)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=Path('data/processed'))
    parser.add_argument('--out', type=Path, default=None)
    parser.add_argument('--regime', choices=REGIMES, required=True)
    parser.add_argument('--models', default='logistic_regression,random_forest,'
                                            'extra_trees,gradient_boosting')
    parser.add_argument('--trials', type=int, default=0,
                        help='candidates per model in an inner 3-fold search; '
                             '0 uses fixed defaults')
    parser.add_argument('--label-threshold', type=float, default=0.01)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    out = args.out or Path(f'results/regime_{args.regime}')
    out.mkdir(parents=True, exist_ok=True)

    X, y, groups, fp_cols, desc_cols = load_data(args.data, args.label_threshold)
    splits, key = folds_for(args.regime, X, y, groups, args.seed)
    print(f'regime={args.regime}  pairs={len(y)}  positives={y.sum()} '
          f'({y.mean():.4f})  trials={args.trials}', flush=True)
    if key is not None:
        print(f'groups={len(set(key))}', flush=True)

    rows = []
    for name in args.models.split(','):
        started = time.time()
        for fold, (train, test) in enumerate(splits, start=1):
            model, space = build(name, fp_cols, desc_cols, args.seed)
            if args.trials > 0:
                inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=args.seed)
                model = RandomizedSearchCV(model, space, n_iter=args.trials,
                                           scoring='average_precision', cv=inner,
                                           random_state=args.seed, n_jobs=1,
                                           error_score='raise')
            model.fit(X.iloc[train], y[train])
            prob = model.predict_proba(X.iloc[test])[:, 1]
            rows.append({'regime': args.regime, 'model': name, 'fold': fold,
                         **score(y[test], prob)})
            pd.DataFrame(rows).to_csv(out / 'cv_metrics.csv', index=False)
        done = pd.DataFrame(rows).query('model == @name')
        print(f'  {name:<22} AUROC {done.auroc.mean():.3f}  '
              f'AUPRC {done.auprc.mean():.3f}  [{time.time() - started:.0f}s]', flush=True)

    summary = (pd.DataFrame(rows).groupby(['regime', 'model'])
               .agg(auroc_mean=('auroc', 'mean'), auroc_sd=('auroc', 'std'),
                    auprc_mean=('auprc', 'mean'), auprc_sd=('auprc', 'std'),
                    positive_rate=('positive_rate', 'mean'))
               .reset_index())
    summary.to_csv(out / 'summary.csv', index=False)
    config = vars(args) | {'models': args.models.split(','),
                           'n_pairs': int(len(y)),
                           'base_rate': float(y.mean()),
                           'n_groups': None if key is None else len(set(key))}
    with open(out / 'run_config.json', 'w') as fh:
        json.dump({k: str(v) if isinstance(v, Path) else v for k, v in config.items()},
                  fh, indent=2)
    print(f'\nwrote {out}/cv_metrics.csv and summary.csv')


if __name__ == '__main__':
    main()
