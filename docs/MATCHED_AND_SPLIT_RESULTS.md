# Matched tuning and the controlled split comparison

Runs from 2026-12-07 that close the two open problems stated at the mid-checkpoint. All
numbers below come from scripts in this repo on the committed splits, seed 42, label
threshold FDR < 0.01 unless stated.

## 1. The CID-to-scaffold drop is real, and it is not a tuning artifact

The mid-checkpoint deck compared GB AUROC 0.883 on the CID split against 0.789 on the
scaffold split and correctly refused to call it a split penalty, because the 0.883 run was
tuned and the 0.789 run used fixed defaults. Running both splits through
`08_fdr_sweep.py` with the same pipeline, the same fixed hyperparameters and the same seed
makes it a controlled comparison.

| Model | CID AUROC | Scaffold AUROC | Δ AUROC | CID AUPRC | Scaffold AUPRC |
|---|---:|---:|---:|---:|---:|
| Random forest | 0.8871 | 0.8158 | −0.071 | 0.6455 | 0.5241 |
| Logistic regression | 0.8771 | 0.7932 | −0.084 | 0.6072 | 0.4711 |
| Gradient boosting | 0.8726 | 0.7890 | −0.084 | 0.6284 | 0.5298 |
| RBF SVM | 0.8682 | 0.7792 | −0.089 | 0.5815 | 0.4519 |

The penalty is 0.071 to 0.089 AUROC and it is consistent across all four model families, so
it is a property of the split rather than of any one model. This also closes the four-way
scaffold gap: every model now has a scaffold score, not just LR and GB. It also holds at every label
cutoff: across the five FDR thresholds the GB gap runs 0.078 to 0.115 and the LR gap 0.074
to 0.084 (`results/fdr_sweep_cid/fdr_sweep.csv` against
`results/fdr_sweep_scaffold/fdr_sweep.csv`).

### Where the 0.883 figure comes from

`05_train_LR_GB.py` constructs `HistGradientBoostingClassifier` without setting
`early_stopping`, so it keeps scikit-learn's `'auto'`, which switches on above 10,000
samples. `06_matched_tuning.py` sets `early_stopping=False`. With every other setting
identical on the CID split:

| `early_stopping` | AUROC | AUPRC |
|---|---:|---:|
| `False` | 0.8726 | 0.6284 |
| `'auto'` | 0.8829 | 0.6378 |

That reproduces the reported 0.883/0.638 exactly, so the 0.010 AUROC difference between the
two scripts is this one flag and nothing else. Roughly 89% of the 0.883 → 0.789 drop is the
split. Quote 0.6284 → 0.5298 as the AUPRC drop; pairing 0.638 with 0.530 mixes the two
configurations.

## 2. Matched tuning reverses the model ranking

`06_matched_tuning.py`, identical 3-candidate × 5-fold grouped search per model, selection
on average precision, held-out CID test set of 9,752 pairs at 13.44% positive. Output in
`results/matched_tuning_m3/`.

| Model | selection CV AP | AUROC | AUPRC | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Logistic regression | 0.6393 | 0.8659 | 0.5790 | 0.4665 | **0.7071** | 0.5622 |
| Gradient boosting | 0.6945 | 0.8789 | 0.6315 | 0.7766 | 0.4348 | 0.5575 |
| **Random forest** | **0.7278** | **0.9015** | **0.6807** | 0.7563 | 0.5065 | **0.6067** |
| Always-negative | — | 0.5000 | 0.1344 | 0 | 0 | 0 |

Random forest wins on AUROC, AUPRC and F1. The earlier result that put gradient boosting
first gave RF a single hyperparameter candidate; given an equal budget RF selects
`n_estimators=400, max_features=0.1, max_depth=None, class_weight=balanced`, none of which
it could reach at one candidate. The CV ordering and the test ordering agree across all
three models. RF also leads on both splits under fixed defaults (table 1), so the original
ranking was an artifact of the unequal budget rather than a property of the models.

Logistic regression with `class_weight=balanced` reaches 0.707 recall against gradient
boosting's 0.435, trading precision for it. Since the dominant error is missed inhibition,
the operating point matters as much as the ranking, and the best model depends on whether a
miss or a false alarm is the more costly error for a screening tool.

Selected parameters and per-candidate CV records are under
`results/matched_tuning_m3/<model>/`.

## 3. SHAP and failure analysis on the scaffold split

The committed `results/shap_failure/` ran against the CID split
(`analysis_config.json` records `rf_svm_quick/splits/cid_split.csv`, 9,752 pairs, 13.4%
positive), which is the split section 7 of the deck identifies as leakier. Re-running on the
scaffold split needs a model fitted on that split's training partition, which is what
`10_fit_for_shap.py` produces. Output in `results/shap_failure_scaffold/`.

The refitted model reproduces the scaffold sweep exactly (AUROC 0.7890085, AUPRC 0.5298216),
so the attributions explain the same model the scaffold numbers describe.

| Descriptor | CID split | Scaffold split |
|---|---:|---:|
| MolWt | 0.298 | **0.554** |
| LogP | 0.338 | 0.314 |
| BertzCT | 0.334 | 0.290 |
| QED | 0.201 | 0.253 |
| FracCSP3 | 0.193 | 0.232 |
| TPSA | 0.181 | 0.045 |
| NumNO | 0.180 | 0.070 |

Mean absolute SHAP, log-odds. The leading descriptor set is stable between splits but the
order moves: molecular weight roughly doubles and becomes the top contributor, while TPSA
and the N/O count fall away. Descriptors hold 2.0 to 2.1 of total mean absolute SHAP against
4.0 to 4.1 for all 1,024 fingerprint bits, so per-feature the descriptors dominate under
both splits.

Errors get worse on unseen chemistry, as expected: false-negative rate 67.0% on the scaffold
split against 56.1% on the CID split, with recall 0.330. Confusion counts are TP 370,
FP 83, TN 8,378, FN 751. The Gram gap persists in the same direction, 71.7% FNR for
Gram-negative against 63.0% for Gram-positive.

### The failure mode is a chemotype, not a scatter of drugs

On the scaffold split the worst-predicted drugs are one chemical family:

| Drug | Class | Positives of 40 | Missed |
|---|---|---:|---:|
| Niridazole | antiparasitics | 39 | 39 |
| Carbadox | vet: anti-infectives | 39 | 39 |
| Ronidazole | vet: antiparasitics | 35 | 35 |
| Tinidazole | antibiotics | 34 | 34 |
| Secnidazole | antiprotozoals | 33 | 33 |
| Metronidazole | antibiotics | 33 | 33 |

Metronidazole, tinidazole, secnidazole, ronidazole and niridazole are 5-nitroimidazoles;
carbadox is a related N-oxide antimicrobial prodrug. The scaffold split put that whole
chemotype in test, and the model misses essentially every inhibitory pair in it. The
selected local example is Metronidazole against *Akkermansia muciniphila*, a true positive
scored at 0.08% inhibition probability.

This is a direct answer to RQ2. The model does not generalise to a chemotype absent from
training, and the cost is concentrated in whole mechanistic classes rather than spread
evenly. The CID split hides this: its worst cases (chlorhexidine, linezolid, novobiocin,
niclosamide, thiostrepton) are unrelated broad-spectrum antimicrobials with no shared
scaffold.

## What is still open

- **SVM matched tuning is incomplete**, 5 of 15 folds. `06_matched_tuning.py --stage compare`
  refuses to run until all four models finish at an equal budget, so the table in section 2
  is three models evaluated with the same code rather than that script's own output. Resume
  with the command below; it reuses finished folds.
- **The matched budget is 3 candidates, not the 20 promised.** A 20-candidate run across four
  models costs roughly 5.5 hours here, almost all of it SVM at about 11 minutes per
  candidate. Three candidates is genuinely matched across models, which is what the fairness
  problem required, but it is a smaller search than the proposal stated and should be
  described that way.
- **All scaffold numbers use fixed defaults, not tuned settings.** Since tuning moved RF a
  long way on the CID split, a tuned scaffold run would likely raise these.

## Commands

```bash
# Resume SVM matched tuning, then produce the official four-model comparison
python src/06_matched_tuning.py --split results/rf_svm_quick/splits/cid_split.csv \
    --out results/matched_tuning_m3 --stage tune --models svm --trials 3 --threads 2
python src/06_matched_tuning.py --split results/rf_svm_quick/splits/cid_split.csv \
    --out results/matched_tuning_m3 --stage compare --trials 3 --threads 2

# The full 20-candidate budget, roughly 5.5 hours; resumable, so it can be interrupted
python src/06_matched_tuning.py --split results/rf_svm_quick/splits/cid_split.csv \
    --out results/matched_tuning_m20 --stage tune --trials 20 --threads 2

# Four-way scaffold evaluation, the remaining gap
python src/08_fdr_sweep.py --split results/scaffold/cid_split.csv \
    --out results/fdr_sweep_scaffold_4way --thresholds 0.01 \
    --models gradient_boosting logistic_regression random_forest svm
```

On Windows set `PYTHONIOENCODING=utf-8` first, since the console uses cp1252 and drug names
in the output will otherwise raise `UnicodeEncodeError`.

## 4. Strain hold-out, and the regime the proposal implied

The third split regime from the proposal. `11_strain_holdout.py` holds out 8 of 40 strains,
Gram balance preserved; unseen strains get an all-zero strain one-hot, so prediction rests on
drug chemistry alone. AUPRC at fixed defaults, FDR < 0.01:

| What is held out | Test pairs | Base rate | LR | GB | RF | Best lift |
|---|---:|---:|---:|---:|---:|---:|
| Bacteria only | 9,564 | 11.0% | 0.778 | 0.833 | 0.841 | 7.7x |
| Drugs only (CID split) | 9,752 | 13.4% | 0.607 | 0.628 | 0.646 | 4.8x |
| Chemotypes (scaffold split) | 9,582 | 11.7% | 0.471 | 0.530 | 0.524 | 4.5x |
| Drugs and bacteria together | 1,950 | 12.5% | 0.532 | 0.509 | 0.581 | 4.6x |

Holding out bacteria alone is the **easiest** regime, not a stress test: every drug is still in
training with 32 labelled rows, so the model recalls a compound's general potency rather than
predicting for a new organism. The combined regime (`--regime combined`) removes both and is the
honest worst case. The ordering says the binding constraint is chemistry, not biology.

## 5. Feature effects by Gram stain

`12_shap_by_gram.py` runs TreeExplainer separately on Gram-positive and Gram-negative held-out
examples of the scaffold model. Descriptor importances correlate at **Spearman 0.997** and
directions agree for **14 of 16** descriptors. The model has learned one chemical rule and applies
it to both groups, so the higher Gram-negative miss rate (71.7% against 63.0%) is that rule
fitting them less well, not a different rule. This answers the proposal's shared-versus-strain-
specific question: shared.

## 6. Whether the attribution is one drug class

`14_shap_drug_class.py` splits the scaffold model's held-out SHAP values by the `drug_class` field
in `drugs.pkl`, then recomputes the global descriptor ranking with each class dropped in turn.

| Drug class | Share of pairs | Share of SHAP mass | Mass per pair |
|---|---:|---:|---:|
| human-targeted drugs | 71.7% | 69.0% | 0.96 |
| antibiotics | 9.4% | 11.5% | 1.23 |
| non-drugs | 6.3% | 6.0% | 0.95 |
| antivirals | 5.6% | 5.2% | 0.92 |

The largest class carries slightly less attribution than its share of rows. Leave-one-class-out
rank correlation against the full ranking is **0.982 at worst** (dropping human-targeted drugs,
72% of the data) and 0.997 or better for every other class, with `desc_MolWt` the top descriptor
in all ten variants. Antibiotics are the only group meaningfully above their weight at 1.23x,
which is what a chemistry-driven model should show. The ranking is not one class's artifact.

## 7. Regression on the continuous growth AUC

`13_regression_auc.py` takes the median `normAUC` across replicates per drug-strain pair from
`data/raw/aucs.tsv`, joins it onto the modelling table (47,825 of 47,825 pairs match, none
dropped), and fits a `HistGradientBoostingRegressor` with the same features, splits and
hyperparameters as the classifier.

| Measure | CID split | Scaffold split |
|---|---:|---:|
| R2 | 0.338 | 0.270 |
| Spearman rho | 0.359 | 0.255 |
| MAE | 0.127 | 0.120 |
| Mean-predictor MAE | 0.164 | 0.153 |
| MAE / median replicate SD | 3.19x | 3.09x |
| AUROC ranking by predicted AUC | 0.868 | 0.792 |
| AUROC, classifier on same split | 0.873 | 0.789 |

Two results. Ranking pairs by predicted growth AUC matches the classifier trained on the hit calls
(0.792 against 0.789 on the scaffold split), so collapsing the growth curve into a binary label
discarded no usable signal. And model error is about **3.1x the median replicate SD**, which is
the noise-floor comparison the proposal asked for: the assay is far more precise than the model,
so the remaining error is the model's. The scaffold penalty appears in regression too (R2 0.338 to
0.270), so it is not an artifact of the classification threshold.
