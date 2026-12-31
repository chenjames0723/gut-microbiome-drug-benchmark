# Predicting drug-induced inhibition of human gut bacteria

How well does chemical structure predict whether a drug inhibits a gut bacterium, and
does that prediction survive contact with chemistry the model has never seen?

Built on the Maier et al. 2018 screen of 1,197 drugs against 40 human gut strains
(47,825 drug-strain pairs, 11.7% inhibitory at FDR < 0.01). Features are Morgan
fingerprints plus 16 physicochemical descriptors; models are logistic regression,
random forest, gradient boosting and an RBF SVM.

## Headline result

![Average precision across four hold-out regimes. Holding out bacteria alone barely hurts;
holding out drugs or chemical scaffolds costs most of the
performance.](docs/figures/holdout_regimes.png)

The same models, features and tuning budget, scored under four hold-out regimes.
AUPRC at fixed defaults, FDR < 0.01.

| What is held out | Test pairs | Base rate | LR | GB | RF |
|---|---:|---:|---:|---:|---:|
| Bacteria only | 9,564 | 11.0% | 0.778 | 0.833 | **0.841** |
| Drugs (grouped on PubChem CID) | 9,752 | 13.4% | 0.607 | 0.628 | **0.646** |
| Chemotypes (Bemis-Murcko scaffold) | 9,582 | 11.7% | 0.471 | **0.530** | 0.524 |
| Drugs and bacteria together | 1,950 | 12.5% | 0.532 | 0.509 | **0.581** |

Holding out bacteria is the *easiest* regime, not a stress test, because every drug is
still in training with 32 labelled rows. The binding constraint is chemistry, not biology.

Moving from a drug-grouped split to a scaffold split costs 0.071 to 0.089 AUROC, and the
penalty is consistent across all four model families, so it is a property of the split
rather than of any one model. It holds at every label threshold tested.

With matched tuning on the drug-grouped split (3 candidates per model, 5-fold grouped
search, selection on average precision), random forest reaches **AUROC 0.9015 and
AUPRC 0.6807** against a 0.1344 base rate.

## The finding that matters

On the scaffold split the errors are not spread evenly. The six worst-predicted drugs are
one chemical family.

| Drug | Positives of 40 | Missed |
|---|---:|---:|
| Niridazole | 39 | 39 |
| Carbadox | 39 | 39 |
| Ronidazole | 35 | 35 |
| Tinidazole | 34 | 34 |
| Secnidazole | 33 | 33 |
| Metronidazole | 33 | 33 |

Five are 5-nitroimidazoles and carbadox is a related N-oxide prodrug. The scaffold split
put that whole chemotype in test and the model misses essentially every inhibitory pair in
it. The drug-grouped split hides this entirely; its worst cases are unrelated
broad-spectrum antimicrobials with no shared scaffold.

For a screening tool this is the difference that counts. A model that degrades gracefully
on unseen chemistry is useful; one that fails on whole mechanistic classes is not, and an
aggregate metric will not tell you which you have.

## Why the numbers are trustworthy

The data has three traps that inflate scores, all documented in `docs/PHASE1.md` and
enforced in code.

- **Each drug occupies 40 rows**, one per strain. A row-level random split leaves every
  test drug present in training, so it measures memorisation rather than prediction.
- **16 structures appear under more than one Prestwick ID.** Grouping on the supplier ID
  instead of the PubChem CID puts identical molecules on both sides of the split.
- **The positive rate is 11.7%**, so accuracy is meaningless. Everything is reported as
  AUPRC against the base rate.

Split construction asserts that no group crosses a fold boundary. Every results directory
carries a `run_config.json` recording the split, seed, threshold and hyperparameters that
produced it.

Two further checks. Ranking pairs by a regressor trained on the continuous growth AUC
matches the classifier trained on binary calls (AUROC 0.792 against 0.789 on the scaffold
split), so thresholding discarded no usable signal. And model error is 3.1x the median
replicate standard deviation of the assay, so the remaining error is the model's, not the
experiment's.

## Repository

| Path | Contents |
|---|---|
| `src/00_download.sh` – `src/04_data_quality.py` | data pipeline and quality audit |
| `src/05_*` – `src/08_*` | training, split regimes, matched tuning, threshold sweeps |
| `src/09_*` – `src/14_*` | SHAP, failure analysis, strain hold-out, regression |
| `docs/PHASE1.md` | data provenance and the quality audit |
| `docs/BENCHMARK.md` | random, grouped and scaffold regimes |
| `docs/MATCHED_AND_SPLIT_RESULTS.md` | full results, with limitations |
| `results/` | every metric, split and figure, with the config that produced it |

## Reproducing

Python 3.13. No data is committed; it rebuilds from two public sources in a few minutes.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

bash   src/00_download.sh          data/raw
python src/01_parse_supplements.py data/raw data/processed
python src/02_fetch_structures.py  data/processed
python src/03_featurize.py         data/processed
python src/04_data_quality.py      data/raw data/processed
```

Step 04 should end with `separation 0.719 vs median replicate SD 0.039 = 18.2x the
noise`. A different number means something upstream went wrong. Use the pinned versions;
pandas 3 changed `DataFrame.stack()` in a way `03_featurize.py` depends on.

Step 00 needs bash. On Windows use Git Bash or WSL, and set `PYTHONIOENCODING=utf-8`,
since drug names will otherwise raise `UnicodeEncodeError` on a cp1252 console.

## Limitations

- **The matched tuning budget is 3 candidates per model.** Genuinely equal across models,
  which is what the fairness problem required, but a small search. A 20-candidate run
  costs roughly 5.5 hours, almost all of it SVM.
- **SVM matched tuning is incomplete**, 5 of 15 folds, so the matched comparison covers
  three models rather than four.
- **All scaffold numbers use fixed defaults.** Tuning moved random forest substantially on
  the drug-grouped split, so a tuned scaffold run would likely raise them.
- Results are single-seed (42). Repeated seeds would put error bars on the split penalty.

## Sources

- Maier et al. 2018, *Nature* 555:623-628, [doi:10.1038/nature25979](https://doi.org/10.1038/nature25979)
- figshare deposit 4813882, per-replicate growth AUCs
- PubChem PUG REST, structures resolved by CID

## Credits

Team project for INFO 5600 (AI for Healthcare), Cornell Tech, Fall 2026.

Data pipeline and quality audit, split-regime benchmark, matched-budget tuning, SHAP and
failure analysis, strain hold-out and growth-AUC regression by James Chen. The random
forest and SVM training module (`src/05_train_RF_SVM.py`, `docs/RF_SVM.md`) was
contributed by a project teammate.

## License

MIT, see `LICENSE`. The underlying screen data is from Maier et al. 2018 and carries its
own terms.
