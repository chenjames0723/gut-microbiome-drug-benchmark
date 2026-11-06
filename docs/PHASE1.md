# Phase 1: data acquisition and feature pipeline

**Scope.** Phase 1 ends with a featurised, audited, model-ready dataset. Modelling,
split design and evaluation are Phase 2 and later and are deliberately not in this
repo. The handoff notes at the bottom are what the next phase needs from us.

**Status:** complete.

## Running it

```bash
python -m venv .venv && . .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt

bash   src/00_download.sh         data/raw
python src/01_parse_supplements.py data/raw data/processed
python src/02_fetch_structures.py  data/processed
python src/03_featurize.py         data/processed
python src/04_data_quality.py      data/raw data/processed
```

Every script takes paths as arguments, so nothing is tied to one machine. End to end
it is a few minutes, most of it the PubChem calls in step 2.

## What the pipeline produces

Written to `data/processed/`:

| File | Contents |
|---|---|
| `pvalues.pkl` | raw 1,197 × 40 adjusted p-value matrix |
| `library.pkl` | Prestwick library with PubChem CIDs parsed from the STITCH IDs |
| `smiles.pkl` | SMILES and molecular formula per CID |
| `strains.pkl` | the 40 strains with Gram stain, phylum, species |
| `drugs.pkl` | one row per drug: identifiers, class, Murcko scaffold |
| `fp.npy` | 1,197 × 1,024 Morgan fingerprints, radius 2 |
| `desc.npy` | 1,197 × 16 physicochemical descriptors |
| `desc_names.pkl` | descriptor column names |
| `pairs.pkl` | long format, one row per usable drug-strain pair, with p-value |
| `data_quality.json` | machine-readable audit summary |

## Dataset as built

| Quantity | Value |
|---|---|
| Drugs | 1,197 |
| Strains | 40 (22 Gram-positive, 18 Gram-negative, 6 phyla) |
| Possible pairs | 47,880 |
| Usable pairs | 47,825 (55 dropped, 0.115%, missing p-value) |
| Positive rate at FDR < 0.01 | 11.69% |
| Structure lookup failures | 0 of 1,197 |
| RDKit parse failures | 0 |
| Distinct Murcko scaffolds | 731 (599 singletons; largest class 144 drugs) |

Features are 1,024-bit Morgan fingerprints (radius 2) plus 16 physicochemical
descriptors including formal charge, TPSA, LogP and Bertz complexity.

## Two checks that say the parse is right

1. **The label rule was not documented, so we recovered it.** The supplement gives
   adjusted p-values and a per-drug hit count but never states the cutoff.
   Re-deriving hits at FDR < 0.01 reproduces the published count for **1,197 of
   1,197 drugs**; 0.05 matches only 791 and 0.10 only 635. The cutoff is 0.01.
2. **The headline figure reproduces.** 203 of 835 human-targeted drugs (**24.3%**)
   inhibit at least one strain, against the ~24% reported in the paper.

## Decisions that affect validity

- **Structures come from identifiers, not names.** Supplementary Table S1 carries
  STITCH IDs of the form `CID1xxxxxxxx`, where the tail is the zero-padded PubChem
  CID. Resolving structures that way gave a 0% failure rate and made the
  name-matching step in the proposal unnecessary.
- **Missing pairs are dropped and counted, never imputed.** Our pandas version no
  longer drops NaN in `DataFrame.stack()`, so the 55 gaps would silently have become
  labels. `03_featurize.py` counts rows before and after and prints the loss.
- **No imputation, no filtering, no class balancing** has been applied. The dataset
  is handed over as measured so Phase 2 owns those choices explicitly.

## Data quality audit

Full output from `04_data_quality.py`; headlines:

- **Class imbalance.** Positives are 11.7% of pairs at FDR < 0.01. A model that
  predicts "never inhibits" scores ~88% accuracy, so accuracy is not a usable metric
  here. Report AUPRC.
- **Measurement noise is not the limiting factor.** Across 52,621 pairs with at least
  two replicates, the median replicate SD of normalised growth AUC is **0.036**, while
  hits and non-hits are separated by **0.719** (mean 0.279 vs 0.998), about **18x**
  the noise.
- **Chemical diversity is uneven.** 731 scaffolds across 1,197 drugs, but 599 are
  singletons and the largest single class (benzene) holds 144 drugs.
- **Bias sits in the strain panel, not in demographics.** There are no human subjects
  in this dataset, so no sex, race or income stratification is possible. The 40 strains
  were chosen for prevalence in reference metagenomes that skew Western and
  industrialised, and the authors' own rarefaction analysis says the panel
  undersamples gut diversity.

## Handoff notes for Phase 2

Four things from Phase 1 that change how the modelling should be set up:

1. **Group splits on `cid`, not on `prestwick_ID`.** 16 structures are entered under
   more than one Prestwick ID, covering 33 rows (1,197 rows, 1,180 unique CIDs).
   Grouping on the Prestwick ID puts identical structures in both train and test.
2. **Each drug occupies 40 rows.** A row-level random split therefore leaves every
   test drug present in training. If the goal is performance on an unseen drug, the
   split has to be grouped.
3. **Use AUPRC as the primary metric**, given the 11.7% base rate, and state the
   base rate next to it.
4. **The label threshold is a choice, not a measurement.** 0.01 is what the authors
   used, but `pairs.pkl` keeps the continuous p-value so Phase 2 can re-derive labels
   at other cutoffs and check whether conclusions move.

`data/raw/aucs.tsv` also holds the per-replicate continuous growth AUCs, so a
regression variant is available without any further download.
