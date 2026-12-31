# Random forest and RBF SVM

`src/05_train_RF_SVM.py` adds a random forest and an RBF SVM under the same grouped
nested-CV protocol as the logistic regression and gradient boosting baselines.

## Run status

The full-data run with one candidate per model has completed. Outputs are committed
under `results/rf_svm_quick/`, covering nested CV metrics, held-out test metrics,
Gram-stratified metrics, the CID split and the fitted parameters. The planned
20-candidate search was not run, so these figures reflect a single parameter candidate
per model and are not tuned performance. The matched-budget comparison in
`docs/MATCHED_AND_SPLIT_RESULTS.md` section 2 is the fair one.

## Setup

Python 3.13, to match the rest of the project.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -r requirements-rf-svm.txt
```

Steps 00-04 of the data pipeline must have been run first. The required inputs are:

- `drugs.pkl`, including `prestwick_ID` and `cid`, with row order matching the feature arrays
- `pairs.pkl`, including `prestwick_ID`, `strain_col` and `pval`, optionally `Gram stain`
- `fp.npy`, `desc.npy` and `desc_names.pkl`

Load pickle files only from trusted sources.

```bash
python src/05_train_RF_SVM.py --trials 20 --jobs 1
```

Nested SVM tuning on roughly 48,000 rows takes a long time. For a pipeline check, use
`--trials 1 --out results/rf_svm_quick`, which keeps five inner and five outer folds but
cuts the candidates. Both models always receive the same number of candidates, though
their runtimes differ. Raising `--jobs` raises memory use, since each concurrent SVM fit
keeps its own cache.

## Evaluation design

1. Group by **PubChem CID** and hold out roughly 20% of CIDs as an independent test set.
   All Prestwick entries and strain interactions sharing a CID stay in the same partition.
2. Positive labels are `pval < 0.01` by default. P-values, hit counts, drug classes and
   drug IDs are excluded from the features.
3. Five outer folds, with a five-fold randomised parameter search inside each outer
   training partition. Both levels group by CID. Outer-fold scores evaluate the tuning
   procedure; the best tuning score is not an unbiased performance estimate.
4. Imputation, descriptor scaling and strain one-hot encoding are fit inside the Pipeline
   on the training fold only. Fingerprint bits are not standardised with the descriptors.
5. RF and SVM use the same partitions and the same number of candidates, selected on
   average precision. The `auprc_ap` column is average precision, which differs from
   trapezoidal PR-AUC; the same definition is used throughout the project.
6. Tuning and fitting happen on the complete training partition before test results are
   reported. Precision, recall and F1 use fixed thresholds, probability 0.5 for RF and
   decision margin 0 for SVM. Thresholds are not selected on test results.
7. The SVM outputs ranking scores rather than probabilities. Probability estimation is
   disabled rather than calibrated, since calibration without CID grouping would leak.

The first run creates `results/cid_split.csv` and later runs reuse it. The script
requires the split file to contain exactly the dataset's CID set. To supply an existing
split, pass a CSV with columns `cid,partition` and values `train`/`test` via `--split`.
CID strings must match their representation in `drugs.pkl`. The seed is fixed; changing
it repeatedly to improve test performance would invalidate the held-out estimate.

## Outputs

Written to `results/rf_svm/` by default. Existing non-empty output directories are not
overwritten.

| File | Purpose |
|---|---|
| `nested_cv_metrics.csv` | AP, AUROC, precision, recall and F1 per outer fold |
| `test_metrics.csv` | Independent test results, always-negative baseline, Gram-group results |
| `test_predictions.csv` | Drug and strain identifiers, true labels, scores, predicted labels |
| `test_curves.png` | Test ROC and PR curves, with a prevalence reference on the PR plot |
| `*_search.csv`, `*_params.json` | Search records and final parameters |
| `*.joblib` | Final models including preprocessing; load only trusted files |
| `cid_split.csv`, `cv_folds.csv` | CID assignments |
| `run_config.json` | Configuration, software versions, input hashes, group counts |

The always-negative baseline has AP equal to prevalence and AUROC 0.5 when the test set
contains both classes. It is a reference point, not a fitted model.

Label-threshold sensitivity, reusing the same CID test partition:

```bash
python src/05_train_RF_SVM.py --label-threshold 0.05 --out results/rf_svm_fdr005
python src/05_train_RF_SVM.py --label-threshold 0.1  --out results/rf_svm_fdr010
```

## Validation record

Synthetic grouping and feature-alignment tests pass. A real-data integration check on a
random 60-CID subset (seed 42, 2,438 pairs) ran five outer folds, five inner folds and
one candidate per model for both RF and SVM, completing final searches, test and
Gram-group metrics, serialisation, search records, split files, config hashes and plots.
That subset run checks that the workflow executes; it does not establish model quality,
and its fitted models are not committed.

The explicit `probability=False` argument to `SVC` was removed because scikit-learn 1.9
deprecates the parameter. Probability estimation remains disabled by default.

## Scope

This module covers RF and SVM binary classification only. Scaffold splits, strain
hold-out, growth-AUC regression and SHAP analysis are implemented elsewhere in `src/`.
A model using strain one-hot features does not establish generalisation to unseen
strains; `src/11_strain_holdout.py` tests that directly. CID grouping separates identical
structures but not chemically similar ones, which is what the scaffold split addresses.

References: [StratifiedGroupKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html),
[SVC](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html).
