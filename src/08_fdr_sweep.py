"""FDR-threshold sensitivity with FIXED hyperparameters (nothing is re-tuned).

The supplement ships already-adjusted p-values, so a different "FDR cutoff" is just a
different threshold on the same matrix. For each cutoff this relabels the pairs, refits the
already-selected model on the SAME train/test partition, and reports how the headline
numbers move. Run it once per split (CID split, scaffold split) to see both.

    python src/08_fdr_sweep.py --split results/matched/cid_split.csv --out results/fdr_sweep_cid
    python src/08_fdr_sweep.py --split results/scaffold/cid_split.csv --out results/fdr_sweep_scaffold

Parameters default to the values reported in docs/LR_GB.md. To use the parameters chosen by
the matched search instead, add --selected-dir results/matched_tuning (reads <model>/selected.json).

AUPRC is not comparable across cutoffs by itself because the positive rate changes; the
`auprc_lift` column (AUPRC / test prevalence) is the like-for-like quantity.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from project_features import load_data  # noqa: E402

spec = importlib.util.spec_from_file_location('matched_core', HERE / '06_matched_tuning.py')
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)

DEFAULT_PARAMS = {
    'gradient_boosting': {'model__learning_rate': 0.1, 'model__max_iter': 200,
                          'model__max_leaf_nodes': 31, 'model__l2_regularization': 0.0},
    'logistic_regression': {'model__C': 0.01, 'model__class_weight': None},
    'random_forest': {'model__n_estimators': 200, 'model__max_depth': 20,
                      'model__min_samples_leaf': 2, 'model__max_features': 'sqrt',
                      'model__class_weight': None},
    'svm': {'model__C': 1, 'model__gamma': 'scale', 'model__class_weight': 'balanced'},
}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, default=Path('data/processed'))
    p.add_argument('--split', type=Path, default=Path('results/matched/cid_split.csv'))
    p.add_argument('--out', type=Path, default=Path('results/fdr_sweep'))
    p.add_argument('--thresholds', type=float, nargs='+', default=[0.001, 0.005, 0.01, 0.05, 0.1])
    p.add_argument('--models', nargs='+', choices=core.MODELS,
                   default=['gradient_boosting', 'logistic_regression'])
    p.add_argument('--selected-dir', type=Path)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--threads', type=int, default=1)
    args = p.parse_args()
    if any(not 0 < t < 1 for t in args.thresholds):
        p.error('Thresholds must be in (0, 1).')
    if args.out.exists() and any(args.out.iterdir()):
        p.error(f'{args.out} is not empty; choose a new --out.')

    X, _, groups, pairs, fp, desc = load_data(args.data, 0.01)   # features do not depend on the cutoff
    pval = pd.to_numeric(pairs.pval, errors='raise').to_numpy()
    sp = pd.read_csv(args.split, dtype=str)
    if set(sp.cid) == set(groups):
        _, train, test = core.get_split(args.split, groups)
    else:
        # Partial split file (e.g. the committed matched split covers only a subset of CIDs):
        # use only the drugs it lists and say so.
        missing = len(set(groups) - set(sp.cid)); extra = len(set(sp.cid) - set(groups))
        print(f'NOTE: split lists {sp.cid.nunique()} CIDs; data has {len(set(groups))}. '
              f'Using only listed CIDs ({missing} data CIDs ignored, {extra} split CIDs not in data).')
        if sp.cid.duplicated().any() or set(sp.partition) != {'train', 'test'}:
            raise ValueError('Split must have unique CIDs and train/test partitions.')
        mp = dict(zip(sp.cid, sp.partition))
        part = np.array([mp.get(g) for g in groups], dtype=object)
        train, test = np.flatnonzero(part == 'train'), np.flatnonzero(part == 'test')
    drug_ids = pairs.prestwick_ID.to_numpy()

    params = {}
    for kind in args.models:
        chosen = args.selected_dir / kind / 'selected.json' if args.selected_dir else None
        if chosen is not None and chosen.exists():
            params[kind] = json.loads(chosen.read_text())['params']
        else:
            if chosen is not None:
                print(f'NOTE: {chosen} not found; {kind} uses the defaults from docs/LR_GB.md.')
            params[kind] = DEFAULT_PARAMS[kind]

    rows = []
    for t in args.thresholds:
        y = (pval < t).astype(int)
        base = {'threshold': t, 'positive_pairs': int(y.sum()), 'positive_rate': float(y.mean()),
                'drugs_with_any_hit': int(len(set(drug_ids[y == 1]))),
                'train_prevalence': float(y[train].mean()), 'test_prevalence': float(y[test].mean()),
                'test_positive_pairs': int(y[test].sum())}
        if len(np.unique(y[train])) < 2 or len(np.unique(y[test])) < 2:
            print(f'threshold {t}: a partition has one class only; skipped.')
            continue
        if y[test].sum() < 30:
            print(f'WARNING threshold {t}: only {int(y[test].sum())} positive test pairs; metrics are noisy.')
        for kind in args.models:
            model, _ = core.build(kind, fp, desc, args.seed)
            model.set_params(**params[kind])
            print(f'threshold {t}: fitting {kind} on {len(train)} pairs', flush=True)
            with threadpool_limits(limits=args.threads):
                core.fit_checked(model, X.iloc[train], y[train], args.threads)
                score = core.ranking_score(model, X.iloc[test])
                pred = model.predict(X.iloc[test])
            m = core.evaluate(y[test], score, pred)
            rows.append({**base, 'model': kind, 'auroc': m['AUROC'], 'auprc': m['AUPRC_AP'],
                         'auprc_lift': m['AUPRC_AP'] / base['test_prevalence'],
                         'precision': m['Precision'], 'recall': m['Recall'], 'f1': m['F1']})

    args.out.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(args.out / 'fdr_sweep.csv', index=False)
    (args.out / 'run_config.json').write_text(json.dumps(
        {'split': str(args.split), 'split_sha256': core.digest(args.split), 'seed': args.seed,
         'params': params, 'note': 'Hyperparameters fixed across cutoffs; not re-tuned.'}, indent=2))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for kind in args.models:
        d = table[table.model == kind].sort_values('threshold')
        axes[0].plot(d.threshold, d.auroc, marker='o', label=kind)
        axes[1].plot(d.threshold, d.auprc, marker='o', label=kind)
        axes[2].plot(d.threshold, d.auprc_lift, marker='o', label=kind)
    d0 = table.drop_duplicates('threshold').sort_values('threshold')
    axes[1].plot(d0.threshold, d0.test_prevalence, '--', color='gray', label='test prevalence')
    for ax, title in zip(axes, ['AUROC', 'AUPRC (AP)', 'AUPRC / prevalence (lift)']):
        ax.set(xscale='log', xlabel='FDR cutoff', title=title)
        ax.axvline(0.01, color='k', ls=':', lw=0.8)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.out / 'fdr_sweep.png', dpi=180)
    show = ['threshold', 'positive_rate', 'drugs_with_any_hit', 'test_prevalence', 'model',
            'auroc', 'auprc', 'auprc_lift']
    print(table[show].round(4).to_string(index=False))


if __name__ == '__main__':
    main()
