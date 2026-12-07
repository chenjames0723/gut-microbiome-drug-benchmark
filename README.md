# INFO 5600 final project

Predicting which drugs inhibit human gut bacteria from chemical structure, using the
Maier et al. 2018 screen (1,197 drugs against 40 gut strains).

**Phase 1 (data and features) is the base of this repo. Modelling, split regimes, matched
tuning, FDR sweeps, SHAP, strain hold-out and Gram analyses were added on top of it; see
`docs/MATCHED_AND_SPLIT_RESULTS.md` for the final results and the commands that produce them.**

## Setup

Python 3.13. From the repo root:

```
python -m venv .venv
.venv\Scripts\Activate.ps1     # Windows PowerShell
source .venv/bin/activate      # macOS / Linux
pip install -r requirements.txt
```

Use the pinned versions. pandas 3 changed `DataFrame.stack()` so it no longer drops
missing values, and `03_featurize.py` relies on that behaviour being what it expects.

## Getting the data

**No data is committed.** It all comes from two public sources and rebuilds in a few
minutes, so everyone generates their own copy instead of syncing files around.

```
bash   src/00_download.sh          data/raw
python src/01_parse_supplements.py data/raw data/processed
python src/02_fetch_structures.py  data/processed
python src/03_featurize.py         data/processed
python src/04_data_quality.py      data/raw data/processed
```

Run them in order. Notes:

- Step 00 needs bash. On Windows use Git Bash or WSL, not PowerShell.
- Step 02 calls PubChem in batches and takes a minute or two.
- Everything written to `data/raw` and `data/processed` is gitignored.

If a run worked, step 04 ends with `separation 0.719 vs median replicate SD 0.039 =
18.2x the noise`. If your numbers differ from that, something upstream went wrong.

## What Phase 1 hands you

`data/processed/` after a full run:

| File | Contents |
|---|---|
| `pairs.pkl` | 47,825 drug-strain pairs with adjusted p-values. The modelling table. |
| `drugs.pkl` | one row per drug: identifiers, class, PubChem CID, Murcko scaffold |
| `fp.npy` | 1,197 x 1,024 Morgan fingerprints, radius 2, row-aligned to `drugs.pkl` |
| `desc.npy` | 1,197 x 16 physicochemical descriptors |
| `desc_names.pkl` | descriptor column names |
| `strains.pkl` | the 40 strains with Gram stain, phylum, species |
| `smiles.pkl`, `library.pkl`, `pvalues.pkl` | intermediates |
| `data_quality.json` | the audit numbers, machine readable |

Labels are not precomputed. `pairs.pkl` keeps the continuous adjusted p-value so you can
threshold it yourself. FDR < 0.01 is what the original authors used.

## Before you start modelling

Read `docs/PHASE1.md`. Four findings from the data quality audit change how the
experiment should be set up, and two of them are easy to get wrong:

1. **Group splits on `cid`, not `prestwick_ID`.** 16 structures appear under more than
   one Prestwick ID, covering 33 rows. Grouping on the Prestwick ID puts identical
   molecules in both train and test.
2. **Each drug occupies 40 rows**, one per strain. A plain row-level random split leaves
   every test drug present in training, so it does not measure performance on an unseen
   drug.
3. **Report AUPRC, not accuracy.** The positive rate is 11.7%, so predicting "never
   inhibits" scores about 88%.
4. **The label threshold is a choice.** Re-derive at other cutoffs and check whether
   conclusions move.

## Sources

- Maier et al. 2018, *Nature* 555:623-628, doi 10.1038/nature25979 (supplementary tables)
- figshare deposit 4813882 (per-replicate growth AUCs)
- PubChem PUG REST (structures, resolved by CID)

## Where the results are

| Doc | Covers |
|---|---|
| `docs/PHASE1.md` | data pipeline and quality audit |
| `docs/LR_GB.md`, `docs/RF_SVM.md` | baseline models |
| `docs/BENCHMARK.md` | random, grouped and scaffold regimes |
| `docs/MATCHED_AND_SPLIT_RESULTS.md` | matched tuning, scaffold drop, SHAP, strain hold-out, Gram effects |
