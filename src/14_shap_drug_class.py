"""Whether the descriptor effects are dominated by one drug class.

The proposal asks that feature importances be checked for dominance by a single drug class.
This takes the scaffold-held-out model, splits the held-out pairs by the class recorded in
drugs.pkl, and reports per-class descriptor effects. It then recomputes the global ranking
with each class dropped in turn, so a ranking that only exists because of one class shows up
as a low correlation against the full ranking.

    python src/14_shap_drug_class.py --out results/shap_by_drug_class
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
    p.add_argument('--out', type=Path, default=Path('results/shap_by_drug_class'))
    p.add_argument('--n-shap', type=int, default=3000)
    p.add_argument('--min-pairs', type=int, default=120)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        p.error(f'{args.out} is not empty; choose a new --out.')
    import shap

    X, y, groups, pairs, fp, desc = load_data(args.data, 0.01)
    drugs = pd.read_pickle(args.data / 'drugs.pkl')
    classes = pairs.prestwick_ID.map(dict(zip(drugs.prestwick_ID, drugs.drug_class))).fillna('unknown').to_numpy()
    sp = pd.read_csv(args.split, dtype=str)
    part = dict(zip(sp.cid, sp.partition))
    test = np.flatnonzero(np.array([part.get(g) == 'test' for g in groups]))

    rng = np.random.default_rng(args.seed)
    take = test if len(test) <= args.n_shap else np.sort(rng.choice(test, size=args.n_shap, replace=False))
    pipeline = joblib.load(args.model)
    names = list(pipeline.named_steps['prep'].get_feature_names_out())
    short = np.array([n.split('__', 1)[1] if '__' in n else n for n in names])
    is_desc = np.array([s.startswith('desc_') for s in short])
    explainer = shap.TreeExplainer(pipeline.named_steps['model'], feature_perturbation='tree_path_dependent')
    Z = pipeline.named_steps['prep'].transform(X.iloc[take])
    values = explainer.shap_values(Z, check_additivity=False)[:, is_desc]
    labels = short[is_desc]
    sampled = classes[take]

    overall = pd.DataFrame({'feature': labels, 'mean_abs_SHAP': np.abs(values).mean(axis=0),
                            'mean_signed_SHAP': values.mean(axis=0)})
    overall['rank'] = overall.mean_abs_SHAP.rank(ascending=False).astype(int)
    overall = overall.sort_values('rank').reset_index(drop=True)

    share = pd.DataFrame({'drug_class': sampled, 'mass': np.abs(values).sum(axis=1)})
    totals = share.groupby('drug_class').agg(pairs_explained=('mass', 'size'), shap_mass=('mass', 'sum'))
    totals['share_of_pairs'] = totals.pairs_explained / totals.pairs_explained.sum()
    totals['share_of_shap_mass'] = totals.shap_mass / totals.shap_mass.sum()
    totals['mass_over_pairs'] = totals.share_of_shap_mass / totals.share_of_pairs
    totals = totals.sort_values('share_of_shap_mass', ascending=False).reset_index()

    per_class, dropped = [], []
    for name in totals.drug_class:
        rows = sampled == name
        if rows.sum() >= args.min_pairs:
            frame = pd.DataFrame({'drug_class': name, 'feature': labels,
                                  'mean_abs_SHAP': np.abs(values[rows]).mean(axis=0),
                                  'mean_signed_SHAP': values[rows].mean(axis=0)})
            frame['rank'] = frame.mean_abs_SHAP.rank(ascending=False).astype(int)
            per_class.append(frame)
        held = ~rows
        if held.sum() < args.min_pairs:
            continue
        without = pd.Series(np.abs(values[held]).mean(axis=0), index=labels).rank(ascending=False)
        full = overall.set_index('feature')['rank'].reindex(without.index)
        dropped.append({'class_dropped': name, 'pairs_remaining': int(held.sum()),
                        'rank_spearman_vs_full': float(without.corr(full, method='spearman')),
                        'top_feature_without': str(without.idxmin()),
                        'top_feature_full': str(overall.feature.iloc[0])})
    per_class = pd.concat(per_class, ignore_index=True)
    dropped = pd.DataFrame(dropped)

    agree = per_class.pivot(index='feature', columns='drug_class', values='rank')
    pairwise = agree.corr(method='spearman')

    args.out.mkdir(parents=True, exist_ok=True)
    overall.to_csv(args.out / 'shap_descriptors_overall.csv', index=False)
    per_class.to_csv(args.out / 'shap_descriptors_by_class.csv', index=False)
    totals.to_csv(args.out / 'shap_mass_by_class.csv', index=False)
    dropped.to_csv(args.out / 'leave_one_class_out_ranking.csv', index=False)
    pairwise.to_csv(args.out / 'rank_correlation_between_classes.csv')
    worst = dropped.rank_spearman_vs_full.min() if len(dropped) else float('nan')
    (args.out / 'run_config.json').write_text(json.dumps(
        {'model': str(args.model), 'split': str(args.split), 'pairs_explained': int(len(take)),
         'seed': args.seed, 'min_pairs_per_class': args.min_pairs,
         'classes_reported': sorted(per_class.drug_class.unique().tolist()),
         'largest_share_of_shap_mass': {'drug_class': str(totals.drug_class.iloc[0]),
                                        'share': float(totals.share_of_shap_mass.iloc[0]),
                                        'share_of_pairs': float(totals.share_of_pairs.iloc[0])},
         'worst_leave_one_class_out_spearman': float(worst), 'scale': 'raw log-odds'}, indent=2))
    print(totals.round(3).to_string(index=False))
    print()
    print(dropped.round(3).to_string(index=False))
    print()
    print('pairwise rank correlation between classes:')
    print(pairwise.round(3).to_string())


if __name__ == '__main__':
    main()
