"""Shared Phase 1 feature loader, preserving the existing RF/SVM schema."""
import numpy as np
import pandas as pd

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

