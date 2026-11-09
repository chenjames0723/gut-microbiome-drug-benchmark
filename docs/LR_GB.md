# Person A: Logistic Regression and Gradient Boosting

## Input and protocol

Use processed Maier et al. drug–strain data from `data/processed/`. The binary inhibitory label is FDR-adjusted p-value < 0.01. Input features are 1024 Morgan fingerprint bits, 16 chemical descriptors and one bacterial strain category (one-hot encoded inside the model pipeline).

Use the shared `results/cid_split.csv` to group all interactions from the same PubChem CID. Approximately 80% of distinct CIDs are for training and 20% are held out for independent testing. On training data, run StratifiedGroupKFold (5 folds) and hyperparameter searches optimizing average precision (AUPRC/AP). Preprocessing is fit inside each fold. Report AUROC, AUPRC, precision, recall and F1. Classification metrics use a probability threshold of 0.5.

## Existing notebook results

| Model | Baseline 5-fold CV AUROC (mean ± SD) | Baseline 5-fold CV AUPRC (mean ± SD) | Tuned CV AUPRC (best search) | Test AUROC | Test AUPRC | Test precision | Test recall | Test F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.8430 ± 0.0246 | 0.5219 ± 0.0448 | 0.6559 | 0.8771 | 0.6072 | 0.6888 | 0.3478 | 0.4622 |
| Gradient Boosting | 0.8855 ± 0.0308 | 0.6933 ± 0.0387 | 0.6959 | 0.8829 | 0.6378 | 0.7616 | 0.4386 | 0.5566 |

Best LR parameters: `C=0.01`, `class_weight=None`. Best histogram gradient boosting parameters: `max_iter=200`, `learning_rate=0.1`, `max_leaf_nodes=31`, `l2_regularization=0.0`.

Test-set positive prevalence: 0.1344. The tuned model-selection CV score is not an unbiased final estimate; use the held-out test metrics for reporting final performance. Gradient Boosting had higher independent-test AUPRC and F1 than Logistic Regression, though results from one split should not be generalized to every new chemical space.

## Reproduce

Run from the repository root, with project dependencies installed:

```bash
python src/05_train_LR_GB.py
```

The script will use the existing `results/cid_split.csv` if present, or generate it once if absent. It writes to `results/person_a_reproduced/` by default to avoid overwriting the original notebook outputs. This script covers baseline grouped CV, training-only tuning, and independent testing; **it does not perform nested CV or scaffold splits**. Those are additional validation steps from the proposal and should be coordinated with Person B.

## Notes on sharing

Do not upload the raw/processed data (gitignored). Share `results/cid_split.csv` so Person A and Person B use the same split. Upload source code and this note first; selectively add result CSV files and plots after confirming with the team. Existing `.joblib` model files are optional and can be regenerated.
