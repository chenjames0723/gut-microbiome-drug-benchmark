# Logistic regression and gradient boosting baselines

## Input and protocol

Processed Maier et al. drug-strain data from `data/processed/`. The binary inhibitory
label is FDR-adjusted p-value < 0.01. Features are 1,024 Morgan fingerprint bits, 16
chemical descriptors and one bacterial strain category, one-hot encoded inside the model
pipeline.

Splits come from `results/cid_split.csv`, which groups all interactions sharing a PubChem
CID so that roughly 80% of distinct CIDs are used for training and 20% held out for
independent testing. Training data runs through `StratifiedGroupKFold` with 5 folds, and
hyperparameter search optimises average precision. Preprocessing is fit inside each fold.
Reported metrics are AUROC, AUPRC, precision, recall and F1, with classification metrics
at a probability threshold of 0.5.

## Results

| Model | Baseline CV AUROC | Baseline CV AUPRC | Tuned CV AUPRC | Test AUROC | Test AUPRC | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic regression | 0.8430 ± 0.0246 | 0.5219 ± 0.0448 | 0.6559 | 0.8771 | 0.6072 | 0.6888 | 0.3478 | 0.4622 |
| Gradient boosting | 0.8855 ± 0.0308 | 0.6933 ± 0.0387 | 0.6959 | 0.8829 | 0.6378 | 0.7616 | 0.4386 | 0.5566 |

Baseline CV figures are mean ± SD over 5 folds. Test-set positive prevalence is 0.1344.

Best LR parameters: `C=0.01`, `class_weight=None`. Best histogram gradient boosting
parameters: `max_iter=200`, `learning_rate=0.1`, `max_leaf_nodes=31`,
`l2_regularization=0.0`.

The tuned model-selection CV score is not an unbiased final estimate; the held-out test
metrics are the ones to quote. Gradient boosting has the higher independent-test AUPRC
and F1 here, but results from one split do not generalise to every new chemical space.

**Two caveats that later work resolved.** This comparison gave the two models unequal
tuning budgets, and the ranking reverses once the budget is matched. The 0.8829 AUROC
above also depends on scikit-learn's `early_stopping='auto'` default, which this script
leaves unset. Both are traced in `docs/MATCHED_AND_SPLIT_RESULTS.md` sections 1 and 2.

## Reproduce

Run from the repository root with dependencies installed:

```bash
python src/05_train_LR_GB.py
```

The script uses `results/cid_split.csv` if present, or generates it once if absent. It
writes to `results/lr_gb_reproduced/` by default so it does not overwrite the
committed outputs. It covers baseline grouped CV, training-only tuning and independent
testing. It does **not** perform nested CV or scaffold splits; those are in
`src/06_split_regimes.py` and `src/07_scaffold_split.py`.
