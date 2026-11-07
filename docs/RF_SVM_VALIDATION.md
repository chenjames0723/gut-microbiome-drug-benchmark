# Random Forest and SVM: Validation Record

## Supplied data

- 1,197 drug entries, 1,180 unique CIDs.
- 47,825 drug-strain pairs.
- 1,024 fingerprint bits and 16 descriptors per drug.
- Inputs loaded successfully using the model training loader.

## Checks completed

- Synthetic grouping and feature-alignment tests: 2 passed.
- Real-data integration check: randomly select 60 CIDs using seed 42 and retain all their observed interactions (2,438 pairs).
- Run five outer folds, five inner folds, and one parameter candidate per model for RF and SVM.
- Both models completed, including final training-only searches, test and Gram-group metrics, model serialization, search records, split files, configuration hashes, and ROC/PR plots.
- Plot inspected for layout and labels.
- Removed the explicit SVC `probability=False` argument because scikit-learn 1.9 deprecates the parameter; probability estimation remains disabled by default. The adjusted configuration was checked with a separate fit and scoring call.

## Limits

The local full-data validation run was interrupted during the first outer fold due to runtime. A separate full-data, one-candidate run has since started in the team Jupyter environment; its latest observed status was RF outer fold 1/5. Completion has not been verified. No full-data performance claim is made. The 20-candidate tuning run has not been executed. The subset run checks that the workflow executes; it does not establish final model quality. Its fitted models and performance figures are not included in the deliverable to avoid confusion with full-data results.

Validation environment: Python 3.12, NumPy 2.5.4, pandas 3.1.1, scikit-learn 1.9.1, matplotlib 3.11.2, joblib 1.6.0. The original Phase 1 dependency pins remain unchanged.

## Continue in the existing Jupyter project

Keep the `Python (INFO5600)` kernel. Copy `src/05_train_RF_SVM.py` into the existing project's `src/` folder. The existing processed data can stay in place.

In Jupyter:

```python
%cd /Users/dongke/info5600_project-main
%pip install "scikit-learn>=1.4,<2" "matplotlib>=3.8,<4" "joblib>=1.3,<2"
```

Restart the kernel if prompted and rerun the `%cd` cell. Then run:

```python
%run src/05_train_RF_SVM.py --trials 1 --jobs 1 --out results/rf_svm_quick
```

This uses ALL processed data and can take a long time even with one candidate. It retains five inner and five outer folds. Do not repeatedly click Run. A later planned 20-candidate run must use a new output folder. Share the saved CID split with the logistic regression and gradient boosting model owners before comparing models.
