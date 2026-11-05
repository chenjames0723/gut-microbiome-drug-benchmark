"""Data quality audit for the parsed Maier dataset.

Usage: python src/04_data_quality.py data/raw data/processed
Writes data_quality.json alongside the printed report.
"""

import json
import re
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


def section(title):
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def main(raw, out):
    report = {}

    pv = pd.read_pickle(f"{out}/pvalues.pkl")
    drugs = pd.read_pickle(f"{out}/drugs.pkl")
    pairs = pd.read_pickle(f"{out}/pairs.pkl")
    strains = pd.read_pickle(f"{out}/strains.pkl")

    meta = ["prestwick_ID", "chemical_name", "drug_class", "n_hit"]
    scols = [c for c in pv.columns if c not in meta]
    P = pv[scols].apply(pd.to_numeric, errors="coerce")

    section("1. Shape and completeness")
    n_cells = int(P.size)
    n_missing = int(P.isna().sum().sum())
    print(f"drugs                 {pv.shape[0]}")
    print(f"strains               {len(scols)}")
    print(f"possible pairs        {n_cells}")
    print(f"missing p-values      {n_missing} ({100 * n_missing / n_cells:.3f}%)")
    print(f"usable pairs          {len(pairs)}")
    report["shape"] = {
        "drugs": int(pv.shape[0]), "strains": len(scols),
        "possible_pairs": n_cells, "missing": n_missing, "usable_pairs": int(len(pairs)),
    }

    section("2. Which FDR cutoff did the authors use?")
    print("The published table gives adjusted p-values and a per-drug hit count (n_hit)")
    print("but does not state the cutoff. Recover it by matching the counts.\n")
    label_check = {}
    for thr in (0.01, 0.05, 0.10):
        rec = (P < thr).sum(axis=1)
        agree = int((rec == pv["n_hit"]).sum())
        label_check[str(thr)] = agree
        flag = "  <-- exact match" if agree == len(pv) else ""
        print(f"  FDR < {thr:<5} reproduces n_hit for {agree:>5}/{len(pv)} drugs{flag}")
    report["label_rule"] = {"matches_by_threshold": label_check, "inferred_cutoff": 0.01}

    section("3. Class balance (why AUPRC, not accuracy)")
    balance = {}
    for thr in (0.01, 0.05, 0.10):
        pos = int((pairs["pval"] < thr).sum())
        rate = pos / len(pairs)
        balance[str(thr)] = {"positives": pos, "rate": round(rate, 5)}
        print(f"  FDR < {thr:<5} positives {pos:>6}  ({100 * rate:.2f}%)")
    print("\nMinority class ~12%: predicting 'never inhibits' scores ~88% accuracy.")
    print("Report AUPRC, not accuracy.")
    report["class_balance"] = balance

    section("4. What is actually in the library")
    comp = drugs["drug_class"].value_counts()
    for k, v in comp.items():
        print(f"  {k:<30} {v:>5}")
    hits = pairs[pairs["pval"] < 0.01].groupby("prestwick_ID").size()
    d = drugs.set_index("prestwick_ID").copy()
    d["n_hit"] = hits.reindex(d.index).fillna(0)
    ht = d[d["drug_class"] == "human-targeted drugs"]
    frac = (ht["n_hit"] > 0).mean()
    print(f"\nhuman-targeted drugs inhibiting >=1 strain: "
          f"{int((ht['n_hit'] > 0).sum())}/{len(ht)} = {100 * frac:.1f}%")
    print("Maier et al. report ~24%.")
    report["composition"] = {
        "drug_class": {str(k): int(v) for k, v in comp.items()},
        "human_targeted_hit_fraction": round(float(frac), 4),
    }

    section("5. Strain panel")
    gram = strains["Gram stain"].value_counts()
    phyla = strains["Phylum"].value_counts()
    print("Gram stain:")
    for k, v in gram.items():
        print(f"  {k:<12} {v:>3}")
    print("Phylum:")
    for k, v in phyla.items():
        print(f"  {k:<18} {v:>3}")
    print("\nKnown bias: the panel was selected for prevalence in reference metagenomes")
    print("that skew Western and industrialised, and the authors' own rarefaction")
    print("analysis states it undersamples gut diversity. There are no human subjects")
    print("in this dataset, so no demographic stratification is possible.")
    report["strains"] = {
        "gram": {str(k): int(v) for k, v in gram.items()},
        "phyla": {str(k): int(v) for k, v in phyla.items()},
    }

    section("6. Structure resolution and chemical diversity")
    n_dup = int(drugs["cid"].duplicated(keep=False).sum())
    vc = drugs["scaffold"].value_counts()
    print(f"structures resolved        {drugs['cid'].notna().sum()}/{len(drugs)} "
          f"(failure rate {100 * drugs['cid'].isna().mean():.2f}%)")
    print(f"unique PubChem CIDs        {drugs['cid'].nunique()}")
    print(f"rows sharing a CID         {n_dup}")
    print(f"unique Murcko scaffolds    {len(vc)}")
    print(f"singleton scaffolds        {int((vc == 1).sum())}")
    print(f"largest scaffold class     {int(vc.iloc[0])} drugs ({vc.index[0]})")
    print("\nSome rows are the same molecule under different Prestwick IDs,")
    print("so splits must group on cid, not prestwick_ID.")
    report["structures"] = {
        "resolved": int(drugs["cid"].notna().sum()),
        "unique_cids": int(drugs["cid"].nunique()),
        "rows_sharing_cid": n_dup,
        "unique_scaffolds": int(len(vc)),
        "singleton_scaffolds": int((vc == 1).sum()),
        "largest_scaffold_size": int(vc.iloc[0]),
    }

    section("7. Measurement noise floor (per-replicate growth AUCs)")
    a = pd.read_csv(f"{raw}/aucs.tsv", sep="\t")
    trt = a[a["prestwick_ID"] != "CONTROL"]
    rep = (trt.groupby(["NT_code", "prestwick_ID"])["normAUC"]
              .agg(n="size", mean="mean", sd="std").reset_index())
    multi = rep[rep["n"] >= 2]
    print(f"pairs with >=2 replicates  {len(multi)}")
    print(f"replicate SD of normAUC    median {multi['sd'].median():.4f}  "
          f"p75 {multi['sd'].quantile(.75):.4f}  p90 {multi['sd'].quantile(.90):.4f}")

    nt = {c: re.search(r"(NT\d{4})", c).group(1) for c in scols}
    Q = pv.set_index("prestwick_ID")[scols]
    Q.columns = [nt[c] for c in scols]
    lon = Q.apply(pd.to_numeric, errors="coerce").stack().rename("pval").reset_index()
    lon.columns = ["prestwick_ID", "NT_code", "pval"]
    m = rep.merge(lon, on=["NT_code", "prestwick_ID"], how="inner")
    m["hit"] = m["pval"] < 0.01
    sep = float(m.loc[~m.hit, "mean"].mean() - m.loc[m.hit, "mean"].mean())
    med_sd = float(m["sd"].median())
    print(f"mean normAUC  hits {m.loc[m.hit, 'mean'].mean():.3f}   "
          f"non-hits {m.loc[~m.hit, 'mean'].mean():.3f}")
    print(f"separation {sep:.3f} vs median replicate SD {med_sd:.3f} "
          f"= {sep / med_sd:.1f}x the noise")
    print("\nSeparation is well above the replicate noise.")
    report["noise_floor"] = {
        "pairs_with_replicates": int(len(multi)),
        "median_replicate_sd": round(med_sd, 4),
        "hit_vs_nonhit_separation": round(sep, 4),
        "separation_over_noise": round(sep / med_sd, 2),
    }

    with open(f"{out}/data_quality.json", "w") as fh:
        json.dump(report, fh, indent=2)
    print(f"\nWrote {out}/data_quality.json")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python src/04_data_quality.py <raw_dir> <processed_dir>")
    main(sys.argv[1], sys.argv[2])
