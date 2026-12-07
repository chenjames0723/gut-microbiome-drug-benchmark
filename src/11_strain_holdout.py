"""Strain hold-out: can chemistry alone predict inhibition for a bacterium never seen in training?

The third split regime from the proposal. Drug-grouped and scaffold splits hold out compounds;
this holds out STRAINS. Every drug stays in training, but a fifth of the bacterial panel is
removed entirely, so at test time the strain one-hot is all zeros (handle_unknown='ignore')
and the prediction rests on the drug's chemistry alone.

    python src/11_strain_holdout.py --out results/strain_holdout

Strains are drawn to keep the Gram balance of the full panel. Hyperparameters are the fixed
defaults from 08_fdr_sweep.py, so these numbers sit beside the other two regimes.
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

sweep = importlib.util.spec_from_file_location('sweep', HERE / '08_fdr_sweep.py')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, default=Path('data/processed'))
    p.add_argument('--out', type=Path, default=Path('results/strain_holdout'))
    p.add_argument('--label-threshold', type=float, default=0.01)
    p.add_argument('--holdout-strains', type=int, default=8)
    p.add_argument('--models', nargs='+', default=['gradient_boosting', 'logistic_regression', 'random_forest'])
    p.add_argument('--regime', choices=['strain', 'combined'], default='strain',
                   help='strain: hold out bacteria only, every drug stays in training. '
                        'combined: hold out bacteria AND the CID test drugs, so neither is seen.')
    p.add_argument('--drug-split', type=Path, default=Path('results/rf_svm_quick/splits/cid_split.csv'))
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--threads', type=int, default=2)
    args = p.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        p.error(f'{args.out} is not empty; choose a new --out.')

    X, y, groups, pairs, fp, desc = load_data(args.data, args.label_threshold)
    strain = pairs.strain_col.to_numpy()
    gram = pairs['Gram stain'].fillna('unknown').astype(str).to_numpy() if 'Gram stain' in pairs else None

    panel = pd.DataFrame({'strain': strain, 'gram': gram}).drop_duplicates('strain')
    rng = np.random.default_rng(args.seed)
    held = []
    for label, sub in panel.groupby('gram'):
        take = max(1, round(args.holdout_strains * len(sub) / len(panel)))
        held += list(rng.choice(sorted(sub.strain), size=min(take, len(sub) - 1), replace=False))
    held = sorted(set(held))
    held_strain = np.isin(strain, held)
    if args.regime == 'strain':
        test = np.flatnonzero(held_strain)
        train = np.flatnonzero(~held_strain)
    else:
        sp = pd.read_csv(args.drug_split, dtype=str)
        part = dict(zip(sp.cid, sp.partition))
        held_drug = np.array([part.get(g) == 'test' for g in groups])
        test = np.flatnonzero(held_strain & held_drug)
        train = np.flatnonzero(~held_strain & ~held_drug)
    if len(np.unique(y[train])) < 2 or len(np.unique(y[test])) < 2:
        raise ValueError('A partition has one class only.')

    rows = []
    for kind in args.models:
        model, _ = core.build(kind, fp, desc, args.seed)
        model.set_params(**{'gradient_boosting': {'model__learning_rate': 0.1, 'model__max_iter': 200,
                                                  'model__max_leaf_nodes': 31, 'model__l2_regularization': 0.0},
                            'logistic_regression': {'model__C': 0.01, 'model__class_weight': None},
                            'random_forest': {'model__n_estimators': 200, 'model__max_depth': 20,
                                              'model__min_samples_leaf': 2, 'model__max_features': 'sqrt',
                                              'model__class_weight': None}}[kind])
        print(f'fitting {kind} on {len(train)} pairs from {40 - len(held)} strains', flush=True)
        with threadpool_limits(limits=args.threads):
            core.fit_checked(model, X.iloc[train], y[train], args.threads)
            score = core.ranking_score(model, X.iloc[test])
            pred = model.predict(X.iloc[test])
        m = core.evaluate(y[test], score, pred)
        rows.append({'model': kind, 'partition': 'held-out strains', **m,
                     'auprc_lift': m['AUPRC_AP'] / float(np.mean(y[test]))})
        if gram is not None:
            for g in np.unique(gram[test]):
                mask = gram[test] == g
                if len(np.unique(y[test][mask])) == 2:
                    mg = core.evaluate(y[test][mask], score[mask], pred[mask])
                    rows.append({'model': kind, 'partition': f'Gram={g}', **mg,
                                 'auprc_lift': mg['AUPRC_AP'] / float(np.mean(y[test][mask]))})
    base = core.evaluate(y[test], np.zeros(len(test)), np.zeros(len(test), dtype=int))
    rows.append({'model': 'always_negative', 'partition': 'held-out strains', **base, 'auprc_lift': 1.0})

    args.out.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(args.out / 'strain_holdout_metrics.csv', index=False)
    (args.out / 'run_config.json').write_text(json.dumps(
        {'regime': args.regime, 'held_out_strains': held, 'n_held_out': len(held),
         'train_strains': 40 - len(held), 'train_pairs': len(train), 'test_pairs': len(test),
         'test_prevalence': float(np.mean(y[test])), 'label_threshold': args.label_threshold,
         'seed': args.seed, 'params': 'fixed defaults from 08_fdr_sweep.py',
         'note': 'Unseen strains get an all-zero strain one-hot, so prediction rests on drug chemistry alone. '
                 'In the strain regime every drug is still in training; the combined regime removes both.'},
        indent=2))
    print(table.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
