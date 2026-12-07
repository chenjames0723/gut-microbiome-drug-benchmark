# Split regimes and published benchmarks

Phase 2 deliverable. Four models scored under three split regimes with identical
features, identical fixed hyperparameters and 5-fold CV, so the only thing varying
between columns is which rows are allowed into training.

Reproduce with:

```bash
python src/06_split_regimes.py --regime random   --out results/regime_random
python src/06_split_regimes.py --regime grouped  --out results/regime_grouped
python src/06_split_regimes.py --regime scaffold --out results/regime_scaffold
```

## The regimes

| Regime | Grouping | What the model has never seen |
|---|---|---|
| random | none, ungrouped `StratifiedKFold` | nothing, every test drug is also in training |
| grouped | PubChem CID (1,180 groups) | the drug |
| scaffold | Bemis-Murcko scaffold (731 groups) | the chemical scaffold |

`random` is the protocol published models use. It is included because the project
needs it as a reference point, not because it is defensible.

## Results

47,825 pairs, label FDR < 0.01, base rate 0.117. Mean over 5 folds, standard
deviation after.

### AUPRC

| Model | random | grouped | scaffold | random minus scaffold |
|---|---|---|---|---|
| Gradient boosting | 0.903 ± 0.004 | 0.711 ± 0.047 | 0.641 ± 0.067 | 0.262 |
| Logistic regression | 0.870 ± 0.006 | 0.543 ± 0.060 | 0.470 ± 0.081 | 0.400 |
| Extra trees | 0.865 ± 0.007 | 0.734 ± 0.053 | 0.682 ± 0.042 | 0.183 |
| Random forest | 0.861 ± 0.008 | 0.750 ± 0.048 | 0.698 ± 0.034 | 0.163 |

### AUROC

| Model | random | grouped | scaffold |
|---|---|---|---|
| Gradient boosting | 0.979 ± 0.002 | 0.898 ± 0.027 | 0.882 ± 0.022 |
| Logistic regression | 0.974 ± 0.001 | 0.829 ± 0.028 | 0.799 ± 0.032 |
| Extra trees | 0.973 ± 0.002 | 0.909 ± 0.018 | 0.885 ± 0.019 |
| Random forest | 0.972 ± 0.002 | 0.921 ± 0.018 | 0.902 ± 0.012 |

A random-guess AUPRC is 0.117 at this base rate, so even the worst scaffold-split
score is well above chance. The question is not whether the models work, but by how
much the published protocol overstates them.

## Three findings

**1. The inflation is large and it is not uniform.** Moving from the published
protocol to unseen chemistry costs between 0.16 and 0.40 AUPRC depending on the
model. AUROC moves far less, between 0.07 and 0.18, so a paper reporting AUROC alone
would show roughly half the degradation that AUPRC exposes.

**2. Random CV cannot tell these models apart.** Under the random split the four
models span 0.042 AUPRC, which is within a couple of standard deviations. Under the
scaffold split they span 0.228, more than five times wider. The protocol that
inflates scores also flattens the differences a model comparison is supposed to
surface.

**3. The ranking changes.** Gradient boosting is best under random CV and third
under both honest regimes. Logistic regression is second under random CV and last by
a wide margin under scaffold. Random forest is fourth under random CV and best under
both honest regimes. A model chosen on random-CV evidence is not the model that
generalises.

Logistic regression is the most inflated of the four, which makes sense: with 1,024
fingerprint bits and 40 rows per drug, a linear model can essentially identify the
drug and recall its label.

## Against the published numbers

| Source | Reported | Protocol | Dataset |
|---|---|---|---|
| McCoubrey et al. 2021 | 0.857 AUROC | `train_test_split`, no grouping | 18,680 interactions, 467 drugs |
| Wang et al. 2023 | 0.791 AUC | repeated random 8:2 | 1,181 compounds, drug level |
| This work, random | 0.972 to 0.979 AUROC | ungrouped 5-fold | 47,825 pairs, 1,197 drugs |
| This work, scaffold | 0.799 to 0.902 AUROC | scaffold-grouped 5-fold | 47,825 pairs, 1,197 drugs |

**These rows are not directly comparable, and that is the point worth making.**
McCoubrey removed low-activity drugs down to 467 of the original library, so their
task has a different class balance and a different chemical space. Wang predicts a
single label per compound rather than per drug-strain pair, which is a different
problem. Our extra trees entry is the closest architectural match to McCoubrey's
tuned extra trees.

What can be said is narrower and still useful. Published work on this dataset reports
performance under a protocol that, on our data and our models, inflates AUPRC by 0.16
to 0.40 and leaves the model ranking unreliable. No published result we found reports
a scaffold split, so no published number describes performance on genuinely novel
chemistry.

## Caveats

Fixed hyperparameters throughout, not tuned. That keeps the regime comparison clean,
since tuning is held constant along with everything else, but the absolute values are
a floor rather than a ceiling.

`src/06_split_regimes.py --trials N` gives every model the same N candidates in an
inner 3-fold search, which is the equal-budget harness Phase 2 called for. It has not
been run at scale. On two cores a run at `--trials 5` is several hours, so the budget
is a decision for whoever picks the task up.

One scaffold holds 144 drugs (benzene) and 599 of the 731 scaffolds are singletons,
so the scaffold folds are uneven. A cluster-based split would be a useful robustness
check.
