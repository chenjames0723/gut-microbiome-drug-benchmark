# Random Forest and SVM

This extension adds `src/05_train_RF_SVM.py` and `requirements-rf-svm.txt`. The original Phase 1 files are unchanged.

## Current run status

The processed data are available. Data loading and the complete workflow on a real-data subset have been verified. A full-data run with one candidate per model has started in Jupyter; its latest observed progress was `random_forest: outer fold 1/5`. Completion and full-data performance have not yet been verified. The planned 20-candidate search has not been completed.

The existing Jupyter run keeps the output path supplied when it was started. The model-based paths below apply to future runs. Do not interrupt or rename an active run's output folder to match this documentation. After it finishes, the completed output folder can be renamed for sharing; retain the saved configuration as a record of the original command.

## Setup and execution

Open a terminal in the project root. Python 3.13 is recommended to match the original project.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-rf-svm.txt
```

On Windows, activate the environment with `.venv\Scripts\activate`. The original dependency pins come from the Phase 1 project. If a pinned version is unavailable, confirm the environment with the team.

This updated archive includes the processed dataset supplied by the team in `data/processed/`. Steps 00–04 do not need to be repeated for model training. The required inputs are:

- `drugs.pkl`: includes `prestwick_ID` and `cid`; row order must match the feature arrays.
- `pairs.pkl`: includes `prestwick_ID`, `strain_col`, and `pval`; optionally includes `Gram stain`.
- `fp.npy`, `desc.npy`, and `desc_names.pkl`.

Load pickle files only from trusted sources.

Run the checks:

```bash
python -m unittest discover -s tests -v
```

Run the training pipeline:

```bash
python src/05_train_RF_SVM.py --trials 20 --jobs 1
```

Nested SVM tuning on approximately 48,000 rows may take substantial time. For an initial pipeline check, use `--trials 1 --out results/rf_svm_quick`. This reduces the number of parameter candidates while retaining five inner and five outer folds. Both models receive the same number of candidates, but their runtime may differ. Increasing `--jobs` increases memory use; each concurrent SVM fit also has its own cache.

## Evaluation design and fair comparison

1. Group by **PubChem CID** and hold out approximately 20% of CIDs as an independent test set. All Prestwick entries and strain interactions sharing a CID remain in the same partition.
2. Define positive labels as `pval < 0.01` by default, following the Phase 1 handoff. P-values, hit counts, drug classes, and drug IDs are excluded from prediction features.
3. Use five outer folds for evaluation, with a five-fold randomized parameter search inside each outer training partition. Both levels group by CID. Outer-fold scores evaluate the tuning procedure; the best tuning score is not treated as an unbiased performance estimate.
4. Fit missing-value imputation, descriptor scaling, and strain one-hot encoding inside the Pipeline using only the corresponding training fold. Molecular fingerprint bits are not standardized with the descriptors.
5. Random Forest and RBF SVM use the same partitions and number of parameter candidates. Select parameters using average precision (AP). The output column `auprc_ap` means average precision, which differs from trapezoidal PR-AUC; use the same definition across the team.
6. Tune and fit on the complete training partition before reporting independent test results. Precision, recall, and F1 use fixed thresholds: probability 0.5 for RF and decision margin 0 for SVM. Thresholds are not selected using test results.
7. SVM outputs ranking scores rather than probabilities. Probability estimation is disabled to avoid introducing internal probability calibration without CID grouping.

The first run creates `results/cid_split.csv`; subsequent runs reuse it. **Share this file and `cv_folds.csv` with the logistic regression and gradient boosting model owners.** Also align the label threshold, inner five-fold procedure, AP definition, number of parameter candidates, and random seed. The script requires the split file to contain exactly the dataset's CID set. Do not repeatedly change the seed to improve test performance.

To use an existing team split, supply a CSV containing `cid,partition`, with partition values `train` and `test`, via `--split path/to/cid_split.csv`. CID strings must match their representation in `drugs.pkl`.

## Outputs

Results are written to `results/rf_svm/` by default. Existing nonempty output directories are not overwritten.

| File | Purpose |
|---|---|
| `nested_cv_metrics.csv` | AP, AUROC, precision, recall, and F1 for each model's five outer folds; report individual folds and their mean/standard deviation |
| `test_metrics.csv` | Independent test results, always-negative baseline, and Gram-group results when available |
| `test_predictions.csv` | Drug and strain identifiers, true labels, model scores, and predicted labels |
| `test_curves.png` | Independent test ROC and PR curves, including a prevalence reference on the PR plot |
| `*_search.csv`, `*_params.json` | Search records and final parameters |
| `*.joblib` | Final models including preprocessing; load only trusted files |
| `cid_split.csv`, `cv_folds.csv` | Shareable CID assignments |
| `run_config.json` | Configuration, software version, input hashes, and group counts |

For constant scores, the always-negative baseline has AP equal to prevalence and AUROC equal to 0.5 when the test set contains both classes. This baseline is not a fitted model.

Example label-threshold sensitivity runs:

```bash
python src/05_train_RF_SVM.py --label-threshold 0.05 --out results/rf_svm_fdr005
python src/05_train_RF_SVM.py --label-threshold 0.1 --out results/rf_svm_fdr010
```

These commands reuse the same CID test partition. Specify the sensitivity analysis in advance and report all planned results rather than repeatedly adjusting the final model based on test performance.

## Scope and validation status

This extension implements the Random Forest and SVM binary classification training module. Scaffold splits, strain hold-out, continuous growth-AUC regression, SHAP, and explanation stability analysis from the proposal are not included. A model using strain one-hot features does not establish generalization to unseen strains. CID grouping separates identical CIDs but does not guarantee separation of chemically similar compounds.

Validation completed on the supplied data: all 1,197 drug entries and 47,825 pairs were read successfully; both grouping/alignment tests passed. The complete nested-CV, fitting, scoring, serialization, CSV export, and plotting workflow completed on a fixed random subset of 60 CIDs (2,438 pairs), with one parameter candidate per model. A full-data run was stopped during its first outer fold because of runtime. Full-data training and the planned 20-candidate search have NOT been completed. Subset performance must not be reported as final project performance. See `RF_SVM_VALIDATION.md` for details.

Official API references: [StratifiedGroupKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html) and [SVC](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html).
