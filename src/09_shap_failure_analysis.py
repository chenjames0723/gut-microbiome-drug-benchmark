"""SHAP attribution and failure-case audit for the fitted Person A Gradient Boosting model.

Run from project root after processed data have been generated:
    python src/09_shap_failure_analysis.py

Or from a Jupyter notebook whose working directory is the project root:
    %run src/09_shap_failure_analysis.py

Dependencies: numpy, pandas, scikit-learn, joblib, matplotlib, shap.
Default input is the *original full-data CID split* and matching trained model.
Do not use results/matched/cid_split.csv (the committed file is a 100-training-CID subset).
Do not use the original fitted model to evaluate the new scaffold split.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline


def hash_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def safe_metric(func, y, v):
    return float(func(y, v)) if np.unique(y).size == 2 else None


def metrics(y, proba, pred):
    y = np.asarray(y, dtype=int)
    pred = np.asarray(pred, dtype=int)
    return {
        'n_pairs': int(len(y)), 'n_positive': int(np.sum(y)),
        'prevalence': float(np.mean(y)),
        'AUROC': safe_metric(roc_auc_score, y, proba),
        'AUPRC_AP': float(average_precision_score(y, proba)) if np.sum(y) > 0 else None,
        'Precision': float(precision_score(y, pred, zero_division=0)),
        'Recall': float(recall_score(y, pred, zero_division=0)),
        'F1': float(f1_score(y, pred, zero_division=0))
    }


def tagged_features(names):
    return [('Fingerprint', n.split('__', 1)[-1]) if n.startswith('fp__') else
            ('Descriptor', n.split('__', 1)[-1]) if n.startswith('desc__') else
            ('Strain', n.split('__', 1)[-1]) if n.startswith('strain__') else
            ('Other', n)
            for n in names]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, default=Path('data/processed'))
    p.add_argument('--model', type=Path, default=Path('results/baseline_LR_GB/gradient_boosting_best.joblib'))
    p.add_argument('--split', type=Path, default=Path('results/rf_svm_quick/splits/cid_split.csv'))
    p.add_argument('--out', type=Path, default=Path('results/shap_failure_person_a'))
    p.add_argument('--n-shap', type=int, default=400)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--threshold', type=float, default=0.5)
    p.add_argument('--allow-performance-mismatch', action='store_true',
                   help='Continue when this model does not reproduce prior test metrics.')
    args = p.parse_args()
    if not 0 < args.threshold < 1 or args.n_shap < 20:
        p.error('--threshold must be in (0,1); --n-shap at least 20.')
    required = [args.model, args.split, *(args.data / n for n in
            ('drugs.pkl', 'pairs.pkl', 'fp.npy', 'desc.npy', 'desc_names.pkl'))]
    missing = [str(s) for s in required if not s.exists()]
    if missing:
        p.error('Missing files:\n  ' + '\n  '.join(missing) +
                '\nGenerate data locally from src/01-03 or supply --data.')
    if args.out.exists() and any(args.out.iterdir()):
        p.error(f'{args.out} is non-empty. Use a fresh --out to protect prior results.')

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from project_features import load_data
    import shap
    import sklearn

    X, y, groups, pairs, fp_cols, desc_cols = load_data(args.data, 0.01)
    groups = np.asarray(groups).astype(str)
    split = pd.read_csv(args.split, dtype={'cid': str, 'partition': str})
    if not {'cid', 'partition'} <= set(split.columns):
        raise ValueError('Split requires cid and partition columns.')
    if split.cid.isna().any() or split.cid.duplicated().any() or set(split.cid) != set(groups):
        raise ValueError('The split does not contain exactly the full dataset CID set. '
                         'The results/matched/cid_split.csv in this archive is partial; do not use it.')
    if set(split.partition) != {'train', 'test'}:
        raise ValueError('Split must have train/test labels.')
    assignment = dict(zip(split.cid, split.partition))
    train_mask = np.array([assignment[g] == 'train' for g in groups])
    test_mask = ~train_mask
    if set(groups[train_mask]) & set(groups[test_mask]):
        raise ValueError('CID leakage in split.')

    # Load only model files created by you or trusted members of your team.
    pipeline = joblib.load(args.model)
    if not isinstance(pipeline, Pipeline) or not {'prep', 'model'} <= set(pipeline.named_steps):
        raise TypeError('Expected fitted Pipeline with prep and model steps.')
    estimator = pipeline.named_steps['model']
    if not isinstance(estimator, HistGradientBoostingClassifier):
        raise TypeError('This SHAP script is designed for the fitted HistGradientBoostingClassifier.')

    ids = np.flatnonzero(test_mask)
    X_test = X.iloc[ids].reset_index(drop=True)
    y_test = y[ids]
    meta = pairs.iloc[ids].reset_index(drop=True)
    pred_proba = np.asarray(pipeline.predict_proba(X_test)[:, 1], dtype=float)
    pred = (pred_proba >= args.threshold).astype(int)
    m = metrics(y_test, pred_proba, pred)
    print('Test-set metrics from the supplied fitted model:', m, flush=True)
    # This check catches using the existing model with a different train/test split.
    same_previous = len(y_test) == 9752 and abs(m['prevalence'] - 0.134434) < 0.001
    close_previous = (m['AUROC'] is not None and abs(m['AUROC'] - 0.8829) < 0.02 and
                      m['AUPRC_AP'] is not None and abs(m['AUPRC_AP'] - 0.6378) < 0.02)
    if not (same_previous and close_previous):
        msg = ('The model/split do NOT reproduce the original held-out baseline. '
               'Do not claim these attributions explain the published 0.883/0.638 model. '
               'Check data paths and the split. New scaffold test needs a retrained model.')
        if not args.allow_performance_mismatch:
            raise ValueError(msg + '\nUse --allow-performance-mismatch only after manually verifying alignment.')
        print('WARNING: ' + msg, flush=True)

    # Enrich with metadata; original label construction and row order never change.
    table = meta.copy()
    table['cid'] = groups[ids]
    table['label'] = y_test.astype(int)
    table['pred_probability'] = pred_proba
    table['prediction'] = pred
    code = y_test * 2 + pred
    table['error_type'] = np.select(
        [code == 0, code == 1, code == 2, code == 3],
        ['TN', 'FP', 'FN', 'TP'], default='unknown')
    table['error'] = table['label'] != table['prediction']
    table['confidence_of_error'] = np.where(table['error'],
                np.where(table['prediction'] == 1, table['pred_probability'],
                         1.0 - table['pred_probability']), np.nan)
    drugs = pd.read_pickle(args.data / 'drugs.pkl')
    requested = [col for col in ['prestwick_ID', 'chemical_name', 'drug_class', 'scaffold']
                 if col in drugs.columns]
    table = table.merge(drugs[requested].drop_duplicates('prestwick_ID'),
                        on='prestwick_ID', how='left', validate='many_to_one')

    args.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out / 'test_predictions_with_errors.csv', index=False)
    pd.DataFrame([m]).to_csv(args.out / 'test_metrics.csv', index=False)
    types = table.error_type.value_counts().reindex(['TP', 'FP', 'TN', 'FN'], fill_value=0)
    types.rename_axis('error_type').reset_index(name='count').to_csv(args.out / 'confusion_counts.csv', index=False)
    fp_cases = table[table.error_type == 'FP'].sort_values('pred_probability', ascending=False)
    fn_cases = table[table.error_type == 'FN'].sort_values('pred_probability', ascending=True)
    pd.concat([fp_cases.head(20), fn_cases.head(20)]).to_csv(
        args.out / 'top_40_confident_errors.csv', index=False)

    # Per-strain denominators are reported to avoid misleading raw error counts.
    strata = ['strain_col']
    for name in ['Gram stain', 'Phylum']:
        if name in table.columns:
            strata.append(name)
    subgroup_frames = []
    for col in strata:
        for level, d in table.groupby(col, dropna=False):
            yp = d.label.to_numpy(dtype=int)
            yhat = d.prediction.to_numpy(dtype=int)
            tn, fp, fn, tp = confusion_matrix(yp, yhat, labels=[0, 1]).ravel()
            subgroup_frames.append({
                'group_by': col, 'group': str(level), 'n_pairs': len(d),
                'n_positive': int(yp.sum()), 'positive_rate': float(yp.mean()),
                'TP': int(tp), 'FP': int(fp), 'TN': int(tn), 'FN': int(fn),
                'FNR': float(fn / (tp + fn)) if (tp + fn) else np.nan,
                'FPR': float(fp / (tn + fp)) if (tn + fp) else np.nan,
                'AUPRC_AP': float(average_precision_score(yp, d.pred_probability)) if yp.sum() else np.nan,
            })
    by_strain = pd.DataFrame(subgroup_frames)
    by_strain.to_csv(args.out / 'error_by_bacterial_group.csv', index=False)

    drugs_by_id = table.groupby(['cid'], as_index=False).agg(
        drug_name=('chemical_name', 'first'), drug_class=('drug_class', 'first'),
        n_pairs=('label', 'size'), n_positive=('label', 'sum'),
        FP=('error_type', lambda s: int((s == 'FP').sum())),
        FN=('error_type', lambda s: int((s == 'FN').sum())),
        mistakes=('error', 'sum'))
    drugs_by_id['error_rate'] = drugs_by_id.mistakes / drugs_by_id.n_pairs
    drugs_by_id.sort_values(['mistakes', 'error_rate'], ascending=False).to_csv(
        args.out / 'error_by_drug.csv', index=False)

    fig, ax = plt.subplots(figsize=(5.8, 4.8))
    cm = confusion_matrix(y_test, pred, labels=[0, 1])
    ax.imshow(cm, cmap='Blues')
    for (r, c), value in np.ndenumerate(cm):
        ax.text(c, r, f'{value:,}', ha='center', va='center',
                color='white' if value > cm.max()/2 else 'black', fontsize=14)
    ax.set(xticks=[0,1], yticks=[0,1],
           xticklabels=['Predicted 0','Predicted 1'],
           yticklabels=['True 0','True 1'], title='Gradient Boosting confusion matrix')
    fig.tight_layout()
    fig.savefig(args.out / 'confusion_matrix.png', dpi=180)
    plt.close(fig)

    gram = by_strain[by_strain.group_by == 'Gram stain']
    if len(gram):
        fig, ax = plt.subplots(figsize=(7, 4.5))
        values = gram.sort_values('group')
        xpos = np.arange(len(values))
        ax.bar(xpos - .18, values.FNR, width=.36, label='False negative rate')
        ax.bar(xpos + .18, values.FPR, width=.36, label='False positive rate')
        ax.set(xticks=xpos, xticklabels=values.group,
               ylabel='Rate (normalized by actual class count)', ylim=(0,1),
               title='Error rates by Gram stain')
        ax.legend()
        fig.tight_layout()
        fig.savefig(args.out / 'errors_by_gram.png', dpi=180)
        plt.close(fig)

    # SHAP: explain model's transformed numeric features, not raw text columns.
    rng = np.random.default_rng(args.seed)
    n = min(args.n_shap, len(X_test))
    chosen = set(rng.choice(len(X_test), size=n, replace=False).tolist())
    if len(fp_cases):
        chosen.add(int(fp_cases.index[0]))
    if len(fn_cases):
        chosen.add(int(fn_cases.index[0]))
    shap_idx = np.array(sorted(chosen), dtype=int)
    data_num = pipeline.named_steps['prep'].transform(X_test.iloc[shap_idx])
    if hasattr(data_num, 'toarray'):
        data_num = data_num.toarray()
    data_num = np.asarray(data_num, dtype=float)
    names = list(map(str, pipeline.named_steps['prep'].get_feature_names_out()))
    if data_num.shape[1] != len(names):
        raise ValueError('Transformed feature names and matrix shape do not align.')
    explainer = shap.TreeExplainer(estimator, model_output='raw',
                                  feature_perturbation='tree_path_dependent')
    raw_values = explainer.shap_values(data_num)
    if isinstance(raw_values, list):
        raw_values = raw_values[-1]
    raw_values = np.asarray(raw_values)
    if raw_values.ndim == 3:
        raw_values = raw_values[:, :, 1]
    if raw_values.shape != data_num.shape:
        raise ValueError(f'Unexpected SHAP shape {raw_values.shape}; expected {data_num.shape}.')
    expected = float(np.ravel(explainer.expected_value)[-1])
    # Additivity should reconstruct raw decision_function (log-odds).
    margin = np.ravel(estimator.decision_function(data_num))
    max_abs_error = float(np.max(np.abs(expected + raw_values.sum(axis=1) - margin)))
    if max_abs_error > 1e-3:
        raise ValueError(f'SHAP additivity check failed: max gap={max_abs_error:.4g}')

    tags = tagged_features(names)
    clean_names = [v for _, v in tags]
    family = [k for k, _ in tags]
    importance = pd.DataFrame({
        'feature': clean_names, 'family': family,
        'mean_abs_SHAP_log_odds': np.abs(raw_values).mean(axis=0),
        'mean_signed_SHAP_log_odds': raw_values.mean(axis=0),
    }).sort_values('mean_abs_SHAP_log_odds', ascending=False)
    importance.to_csv(args.out / 'shap_feature_importance.csv', index=False)
    family_tbl = importance.groupby('family', as_index=False).agg(
        feature_count=('feature', 'size'),
        sum_mean_abs_SHAP=('mean_abs_SHAP_log_odds', 'sum'),
        mean_mean_abs_SHAP=('mean_abs_SHAP_log_odds', 'mean'))
    family_tbl.to_csv(args.out / 'shap_feature_families.csv', index=False)

    top = importance.head(25).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.barh(top['feature'], top['mean_abs_SHAP_log_odds'])
    ax.set(xlabel='Mean |SHAP| (raw log-odds)',
           title='Top 25 model features: Gradient Boosting')
    fig.tight_layout()
    fig.savefig(args.out / 'shap_top_features.png', dpi=200, bbox_inches='tight')
    plt.close(fig)

    desc_indices = [i for i, kind in enumerate(family) if kind == 'Descriptor']
    if desc_indices:
        desc_values = raw_values[:, desc_indices]
        desc_names = [clean_names[i] for i in desc_indices]
        desc_im = importance[importance.family == 'Descriptor']
        desc_im.to_csv(args.out / 'shap_descriptors.csv', index=False)
        top_desc = desc_im.head(min(6, len(desc_im))).feature.tolist()
        fig, axes = plt.subplots(len(top_desc), 1, figsize=(7.5, 2.5*len(top_desc)), squeeze=False)
        for ax, col in zip(axes.ravel(), top_desc):
            i = clean_names.index(col)
            ax.scatter(data_num[:, i], raw_values[:, i], alpha=.35, s=13)
            ax.axhline(0, linestyle='--', linewidth=1)
            ax.set(xlabel=f'{col} (imputed/scaled model input)',
                   ylabel='SHAP (log-odds)')
        fig.suptitle('Chemical descriptor effects (model associations, not causes)')
        fig.tight_layout()
        fig.savefig(args.out / 'shap_descriptor_dependence.png', dpi=190)
        plt.close(fig)

    # Two representative failure cases: very confident false positive / false negative.
    local = []
    for label, source in [('FP', fp_cases), ('FN', fn_cases)]:
        if len(source) == 0:
            continue
        idx = int(source.index[0]); j = np.where(shap_idx == idx)[0]
        if not len(j):
            raise RuntimeError('Chosen failure case absent from SHAP sample.')
        j = int(j[0])
        contributions = pd.DataFrame({'feature': clean_names, 'family': family,
                                      'SHAP_log_odds': raw_values[j], 'model_input': data_num[j]})
        contributions['abs_SHAP'] = contributions.SHAP_log_odds.abs()
        contributions.sort_values('abs_SHAP', ascending=False).head(25).to_csv(
            args.out / f'shap_{label.lower()}_top_contributions.csv', index=False)
        example = source.iloc[0]
        local.append({'error_type': label, 'prestwick_ID': str(example.prestwick_ID),
                      'drug': str(example.get('chemical_name','')),
                      'strain': str(example.strain_col), 'CID': str(example.cid),
                      'actual_label': int(example.label),
                      'predicted_probability': float(example.pred_probability)})
        from shap import Explanation
        ex = Explanation(values=raw_values[j], base_values=expected,
                         data=data_num[j], feature_names=clean_names)
        plt.figure()
        shap.plots.waterfall(ex, max_display=14, show=False)
        plt.gcf().savefig(args.out / f'shap_waterfall_{label.lower()}.png',
                          dpi=190, bbox_inches='tight')
        plt.close('all')
    pd.DataFrame(local).to_csv(args.out / 'shap_explained_error_examples.csv', index=False)

    record = {
        'model_file': str(args.model), 'model_sha256': hash_file(args.model),
        'split_file': str(args.split), 'split_sha256': hash_file(args.split),
        'data_dir': str(args.data), 'out_dir': str(args.out),
        'seed': args.seed, 'positive_label': 'pval < 0.01',
        'classification_threshold': args.threshold,
        'shap_samples': len(shap_idx), 'shap_output_scale': 'raw log odds (not probability)',
        'shap_method': 'TreeExplainer tree_path_dependent',
        'shap_additivity_max_abs_error': max_abs_error,
        'test_metrics': m, 'confusion_counts': types.to_dict(),
        'scikit_learn_version': sklearn.__version__, 'shap_version': shap.__version__,
        'study_limitations': [
            'Observational model explanation, not chemical causation.',
            'FDR-adjusted p-value is the outcome label, not a clinical outcome.',
            'SHAP depends on the data distribution, correlated fingerprints and strain identity.',
            'Original CID holdout is not a scaffold-disjoint new-chemotype test.',
        ],
    }
    (args.out / 'analysis_config.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
    print('\nSaved SHAP and failure-case outputs to:', args.out, flush=True)
    print('Confusion counts:', types.to_dict(), flush=True)
    print('Top SHAP features:\n', importance.head(10).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
