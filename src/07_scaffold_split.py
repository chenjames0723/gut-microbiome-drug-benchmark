"""Scaffold-grouped train/test split plus scaffold-grouped inner CV folds.

Outputs use the repo's existing file formats, so the current scripts need no edits:

    python src/07_scaffold_split.py --out results/scaffold
    python src/06_matched_tuning.py --split results/scaffold/cid_split.csv \
        --folds results/scaffold/cv_folds.csv --out results/matched_scaffold

Rules
  * The unit of splitting is the Bemis-Murcko scaffold (drugs.pkl column `scaffold`).
    Every CID that shares a scaffold lands on the same side, and all 40 strain rows
    of a drug travel with it.
  * Acyclic drugs all carry the sentinel '__ACYCLIC__'. Left alone they would form one
    giant pseudo-family that goes wholesale to one side, so each is treated as its own
    group unless --acyclic-one-group is passed.
  * Scaffold families with at least --force-train-above drugs (benzene has 144) always
    go to training. They are the common chemotypes, not the novel ones, and one such
    family landing in the test set would make the test set a single-family exam.
  * Among --draws random assignments of the remaining small families, keep the one whose
    pair-level positive rate is closest to the overall rate, so AUPRC stays comparable.
  * Inner folds are StratifiedGroupKFold over scaffold groups, so tuning cannot leak
    between near analogues either.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ACYCLIC = '__ACYCLIC__'


def build_cid_table(drugs, pairs, threshold, acyclic_one_group):
    if 'scaffold' not in drugs:
        raise ValueError('drugs.pkl has no `scaffold` column; rerun src/03_featurize.py.')
    cid = drugs.cid.map(str)          # same conversion as project_features.load_data
    by_id = pd.Series(cid.to_numpy(), index=drugs.prestwick_ID)
    pair_cid = pairs.prestwick_ID.map(by_id)
    if pair_cid.isna().any():
        raise ValueError('Some pairs have no matching drug row.')
    pos = (pd.to_numeric(pairs.pval, errors='raise') < threshold).astype(int)
    counts = pd.DataFrame({'cid': pair_cid.to_numpy(), 'y': pos.to_numpy()}) \
        .groupby('cid').agg(n_pairs=('y', 'size'), n_pos=('y', 'sum')).reset_index()
    table = pd.DataFrame({'cid': cid, 'scaffold': drugs.scaffold.astype(str)})
    clash = table.groupby('cid').scaffold.nunique()
    if (clash > 1).any():
        raise ValueError(f'CIDs with more than one scaffold: {list(clash[clash > 1].index[:5])}')
    table = table.drop_duplicates('cid').merge(counts, on='cid', how='inner')  # CIDs seen in pairs
    table['group'] = table.scaffold
    if not acyclic_one_group:
        mask = table.scaffold == ACYCLIC
        table.loc[mask, 'group'] = 'acyclic_' + table.loc[mask, 'cid']
    return table.sort_values('cid').reset_index(drop=True)


def draw_test_groups(groups, test_frac, force_train_above, draws, seed):
    """Random scaffold-family assignment; returns the set of test group ids."""
    n_cids = int(groups.n_cids.sum())
    target = test_frac * n_cids
    overall = groups.n_pos.sum() / groups.n_pairs.sum()
    pool = groups[groups.n_cids < force_train_above]
    if pool.n_cids.sum() < target:
        raise ValueError('Not enough small scaffold families to fill the test set; '
                         'raise --force-train-above.')
    best, best_gap = None, np.inf
    for k in range(draws):
        order = np.random.default_rng(seed * 100003 + k).permutation(len(pool))
        chosen, size = [], 0
        for i in order:
            if size >= target:
                break
            chosen.append(i)
            size += int(pool.n_cids.iloc[i])
        sel = pool.iloc[chosen]
        gap = abs(sel.n_pos.sum() / sel.n_pairs.sum() - overall)
        if gap < best_gap:
            best, best_gap = set(sel.group), gap
    return best


def inner_folds(table, partition, seed, n_folds=5):
    """Scaffold-grouped StratifiedGroupKFold on training CIDs, at the drug (CID) level."""
    train = table[partition == 'train'].reset_index(drop=True)
    # Expand to pair-level weights so stratification sees the positive rate, not just counts.
    rows = train.loc[train.index.repeat(train.n_pairs)].reset_index(drop=True)
    y = np.concatenate([np.r_[np.ones(int(p)), np.zeros(int(n - p))]
                        for n, p in zip(train.n_pairs, train.n_pos)]).astype(int)
    folds = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold_of = np.full(len(rows), -1)
    for f, (_, va) in enumerate(folds.split(np.zeros(len(rows)), y, rows.group.to_numpy()), 1):
        fold_of[va] = f
    rows['outer_fold'] = fold_of
    per_cid = rows.groupby('cid').outer_fold.agg(['min', 'max']).reset_index()
    if (per_cid['min'] != per_cid['max']).any():
        raise ValueError('A CID was split across folds.')
    out = per_cid.rename(columns={'min': 'outer_fold'})[['cid', 'outer_fold']]
    for f in range(1, n_folds + 1):
        ys = y[fold_of == f]
        if len(np.unique(ys)) != 2:
            raise ValueError(f'Fold {f} lacks one class; change --seed.')
    return out.sort_values('cid').reset_index(drop=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, default=Path('data/processed'))
    p.add_argument('--out', type=Path, default=Path('results/scaffold'))
    p.add_argument('--old-split', type=Path, default=Path('results/matched/cid_split.csv'),
                   help='Existing CID split, used only to measure its scaffold overlap.')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--test-frac', type=float, default=0.2)
    p.add_argument('--label-threshold', type=float, default=0.01)
    p.add_argument('--force-train-above', type=int, default=20)
    p.add_argument('--draws', type=int, default=500)
    p.add_argument('--acyclic-one-group', action='store_true')
    args = p.parse_args()
    if not 0 < args.test_frac < 0.5:
        p.error('--test-frac must be in (0, 0.5).')
    if args.out.exists() and any(args.out.iterdir()):
        p.error(f'{args.out} is not empty; choose a new --out so splits are never overwritten.')

    drugs = pd.read_pickle(args.data / 'drugs.pkl').reset_index(drop=True)
    pairs = pd.read_pickle(args.data / 'pairs.pkl').reset_index(drop=True)
    table = build_cid_table(drugs, pairs, args.label_threshold, args.acyclic_one_group)

    groups = table.groupby('group').agg(n_cids=('cid', 'size'), n_pairs=('n_pairs', 'sum'),
                                        n_pos=('n_pos', 'sum')).reset_index()
    test_groups = draw_test_groups(groups, args.test_frac, args.force_train_above,
                                   args.draws, args.seed)
    table['partition'] = np.where(table.group.isin(test_groups), 'test', 'train')
    assert not (set(table.group[table.partition == 'train']) & set(table.group[table.partition == 'test']))

    folds = inner_folds(table, table.partition, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    table[['cid', 'partition']].to_csv(args.out / 'cid_split.csv', index=False)
    folds.to_csv(args.out / 'cv_folds.csv', index=False)
    table[['cid', 'scaffold', 'group', 'partition', 'n_pairs', 'n_pos']].to_csv(
        args.out / 'scaffold_groups.csv', index=False)

    def block(mask):
        t = table[mask]
        return {'cids': int(len(t)), 'pairs': int(t.n_pairs.sum()),
                'positive_rate': float(t.n_pos.sum() / t.n_pairs.sum()),
                'scaffold_groups': int(t.group.nunique())}
    summary = {'seed': args.seed, 'label_threshold': args.label_threshold,
               'force_train_above': args.force_train_above,
               'acyclic_handling': 'one group' if args.acyclic_one_group else 'each its own group',
               'acyclic_cids': int((table.scaffold == ACYCLIC).sum()),
               'overall': block(table.partition.notna()),
               'train': block(table.partition == 'train'), 'test': block(table.partition == 'test'),
               'scaffold_groups_shared_between_train_and_test': 0}
    if args.old_split.exists():
        old = pd.read_csv(args.old_split, dtype=str)
        merged = table.merge(old.rename(columns={'partition': 'old'}), on='cid', how='inner')
        cyc = merged[merged.scaffold != ACYCLIC]
        train_scaf = set(cyc.scaffold[cyc.old == 'train'])
        test_cyc = cyc[cyc.old == 'test']
        summary['old_cid_split_leakage'] = {
            'test_drugs_with_ring_scaffold': int(len(test_cyc)),
            'share_whose_scaffold_also_in_training': float(test_cyc.scaffold.isin(train_scaf).mean()),
            'note': 'Fraction of old CID-split test drugs that have a training analogue with the same scaffold.'}
    (args.out / 'split_summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
