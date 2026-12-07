"""Feature effects split by Gram stain, on the scaffold-held-out model.

The proposal asks to compare feature effects across Gram-positive and Gram-negative strains,
not only error rates. This takes the model behind the scaffold numbers, samples held-out
examples from each Gram group and reports mean absolute and mean signed SHAP per descriptor,
so magnitude and direction can be compared side by side.

    python src/12_shap_by_gram.py --out results/shap_by_gram
"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from project_features import load_data  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, default=Path('data/processed'))
    p.add_argument('--model', type=Path, default=Path('results/scaffold/gradient_boosting_scaffold.joblib'))
    p.add_argument('--split', type=Path, default=Path('results/scaffold/cid_split.csv'))
    p.add_argument('--out', type=Path, default=Path('results/shap_by_gram'))
    p.add_argument('--n-shap', type=int, default=400)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        p.error(f'{args.out} is not empty; choose a new --out.')
    import shap

    X, y, groups, pairs, fp, desc = load_data(args.data, 0.01)
    sp = pd.read_csv(args.split, dtype=str)
    part = dict(zip(sp.cid, sp.partition))
    test = np.flatnonzero(np.array([part.get(g) == 'test' for g in groups]))
    gram = pairs['Gram stain'].fillna('unknown').astype(str).to_numpy()
    pipeline = joblib.load(args.model)
    names = list(pipeline.named_steps['prep'].get_feature_names_out())
    short = [n.split('__', 1)[1] if '__' in n else n for n in names]
    explainer = shap.TreeExplainer(pipeline.named_steps['model'], feature_perturbation='tree_path_dependent')

    rng = np.random.default_rng(args.seed)
    frames, counts = [], {}
    for g in ('positive', 'negative'):
        ids = test[gram[test] == g]
        if len(ids) == 0:
            continue
        take = ids if len(ids) <= args.n_shap else rng.choice(ids, size=args.n_shap, replace=False)
        counts[g] = int(len(take))
        Z = pipeline.named_steps['prep'].transform(X.iloc[take])
        values = explainer.shap_values(Z, check_additivity=False)
        frame = pd.DataFrame({'feature': short,
                              'mean_abs_SHAP': np.abs(values).mean(axis=0),
                              'mean_signed_SHAP': values.mean(axis=0)})
        frame['gram'] = g
        frames.append(frame[frame.feature.str.startswith('desc_')])
    table = pd.concat(frames, ignore_index=True)
    wide = table.pivot(index='feature', columns='gram', values=['mean_abs_SHAP', 'mean_signed_SHAP'])
    wide.columns = [f'{a}_{b}' for a, b in wide.columns]
    wide = wide.sort_values('mean_abs_SHAP_positive', ascending=False).reset_index()
    wide['abs_rank_positive'] = wide.mean_abs_SHAP_positive.rank(ascending=False).astype(int)
    wide['abs_rank_negative'] = wide.mean_abs_SHAP_negative.rank(ascending=False).astype(int)
    wide['direction_agrees'] = np.sign(wide.mean_signed_SHAP_positive) == np.sign(wide.mean_signed_SHAP_negative)

    args.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out / 'shap_descriptors_by_gram_long.csv', index=False)
    wide.to_csv(args.out / 'shap_descriptors_by_gram.csv', index=False)
    rho = wide[['abs_rank_positive', 'abs_rank_negative']].corr(method='spearman').iloc[0, 1]
    (args.out / 'run_config.json').write_text(json.dumps(
        {'model': str(args.model), 'split': str(args.split), 'examples_per_group': counts,
         'seed': args.seed, 'rank_spearman_positive_vs_negative': float(rho),
         'directions_agreeing': int(wide.direction_agrees.sum()), 'descriptors': int(len(wide)),
         'scale': 'raw log-odds'}, indent=2))
    print(wide[['feature', 'mean_abs_SHAP_positive', 'mean_abs_SHAP_negative',
                'mean_signed_SHAP_positive', 'mean_signed_SHAP_negative', 'direction_agrees']].head(8).round(3).to_string(index=False))
    print(f'\nSpearman rank correlation of descriptor importance, Gram+ vs Gram-: {rho:.3f}')
    print(f'Directions agree for {int(wide.direction_agrees.sum())} of {len(wide)} descriptors')


if __name__ == '__main__':
    main()
