import sys, json, warnings, re
warnings.filterwarnings("ignore")
import pandas as pd, numpy as np

RAW = sys.argv[1]
OUT = sys.argv[2]

pv = pd.read_excel(f"{RAW}/m5.xlsx", sheet_name="S3a. Adjusted p-values")
meta_cols = ["prestwick_ID", "chemical_name", "drug_class", "n_hit"]
strain_cols = [c for c in pv.columns if c not in meta_cols]
print(f"S3a: {pv.shape[0]} drugs x {len(strain_cols)} strains")
print("drug_class counts:\n", pv["drug_class"].value_counts().to_string())

P = pv[strain_cols].apply(pd.to_numeric, errors="coerce")
n_cells = P.size
n_missing = int(P.isna().sum().sum())
print(f"\npair cells={n_cells}  missing={n_missing} ({100*n_missing/n_cells:.2f}%)")

# The paper never states the FDR cutoff, so find the one that reproduces n_hit.
for thr in (0.01, 0.05, 0.1):
    rec = (P < thr).sum(axis=1)
    agree = int((rec == pv["n_hit"]).sum())
    print(f"  thr={thr}: recomputed n_hit matches published for {agree}/{len(pv)} drugs"
          f"  (mean recomputed {rec.mean():.2f} vs published {pv['n_hit'].mean():.2f})")

lib = pd.read_excel(f"{RAW}/m3.xlsx", sheet_name="S1a. Prestwick_Libery")
lib = lib.rename(columns={"chemical name": "lib_name", "STITCH4 id": "stitch"})
def cid_of(s):
    if not isinstance(s, str): return None
    m = re.fullmatch(r"CID\d(\d{8})", s.strip())
    return int(m.group(1)) if m else None
lib["cid"] = lib["stitch"].map(cid_of)
print(f"\nS1a: {len(lib)} rows, CID parsed for {lib['cid'].notna().sum()}")
print("target species:\n", lib["target species"].value_counts().to_string())

sp = pd.read_excel(f"{RAW}/m4.xlsx", sheet_name="S2. Species selection", header=2)
sp = sp[sp["NT data base"].astype(str).str.match(r"NT\d+", na=False)].copy()
print(f"\nS2: {len(sp)} strains; gram:\n", sp["Gram stain"].value_counts().to_string())
print("phyla:\n", sp["Phylum"].value_counts().to_string())

def nt_of(col):
    m = re.search(r"\((?:NT)?(NT\d+)\)", col) or re.search(r"(NT\d{4})", col)
    return m.group(1) if m else None
hdr = pd.DataFrame({"col": strain_cols})
hdr["NT"] = hdr["col"].map(nt_of)
print(f"\nstrain header -> NT parsed: {hdr['NT'].notna().sum()}/{len(hdr)}")
print("unparsed:", hdr[hdr['NT'].isna()]['col'].tolist())

merged = hdr.merge(sp, left_on="NT", right_on="NT data base", how="left")
print(f"strain metadata matched: {merged['Phylum'].notna().sum()}/{len(hdr)}")
print("unmatched:", merged[merged['Phylum'].isna()]['col'].tolist())

pv.to_pickle(f"{OUT}/pvalues.pkl"); lib.to_pickle(f"{OUT}/library.pkl")
merged.to_pickle(f"{OUT}/strains.pkl")
json.dump({"n_drugs": int(pv.shape[0]), "n_strains": len(strain_cols),
           "n_cells": int(n_cells), "n_missing": n_missing}, open(f"{OUT}/parse_stats.json","w"))
