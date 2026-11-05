import sys, warnings; warnings.filterwarnings("ignore")
import pandas as pd, numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, Crippen, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Chem import rdFingerprintGenerator
RDLogger.DisableLog("rdApp.*")

OUT = sys.argv[1]
pv   = pd.read_pickle(f"{OUT}/pvalues.pkl")
lib  = pd.read_pickle(f"{OUT}/library.pkl")
sm   = pd.read_pickle(f"{OUT}/smiles.pkl")
strains = pd.read_pickle(f"{OUT}/strains.pkl")
smcol = "ConnectivitySMILES" if "ConnectivitySMILES" in sm.columns else "CanonicalSMILES"

drugs = (pv[["prestwick_ID","chemical_name","drug_class","n_hit"]]
         .merge(lib[["prestwick_ID","cid","target species"]].drop_duplicates("prestwick_ID"),
                on="prestwick_ID", how="left")
         .merge(sm[["cid", smcol]], on="cid", how="left"))
print(f"drugs={len(drugs)}  with SMILES={drugs[smcol].notna().sum()}  "
      f"SMILES failure rate={100*drugs[smcol].isna().mean():.2f}%")
dup = drugs["cid"].duplicated(keep=False)
print(f"drugs sharing a CID with another drug (same structure): {dup.sum()}")

gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
DESCS = {
 "MolWt":Descriptors.MolWt, "LogP":Crippen.MolLogP, "TPSA":rdMolDescriptors.CalcTPSA,
 "HBD":rdMolDescriptors.CalcNumHBD, "HBA":rdMolDescriptors.CalcNumHBA,
 "RotB":rdMolDescriptors.CalcNumRotatableBonds, "AromRings":rdMolDescriptors.CalcNumAromaticRings,
 "FracCSP3":rdMolDescriptors.CalcFractionCSP3, "HeavyAtoms":lambda m: m.GetNumHeavyAtoms(),
 "RingCount":rdMolDescriptors.CalcNumRings, "MolMR":Crippen.MolMR, "BertzCT":Descriptors.BertzCT,
 "FormalCharge":Chem.GetFormalCharge, "NumNO":Descriptors.NOCount,
 "BasicN":lambda m: sum(1 for a in m.GetAtoms() if a.GetSymbol()=="N" and a.GetTotalNumHs()>=0
                        and not a.GetIsAromatic() and a.GetDegree()<=3),
 "QED":Descriptors.qed,
}
fps, drows, scaf, bad = [], [], [], []
for i, r in drugs.iterrows():
    s = r[smcol]
    mol = Chem.MolFromSmiles(s) if isinstance(s, str) else None
    if mol is None:
        bad.append(r["prestwick_ID"]); fps.append(None); drows.append(None); scaf.append(None); continue
    fps.append(np.array(gen.GetFingerprint(mol), dtype=np.uint8))
    drows.append([f(mol) for f in DESCS.values()])
    try:
        sc = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
    except Exception:
        sc = ""
    scaf.append(sc if sc else "__ACYCLIC__")
print(f"RDKit parse failures: {len(bad)}")

drugs["scaffold"] = scaf
ok = drugs["scaffold"].notna()
drugs = drugs[ok].reset_index(drop=True)
FP = np.vstack([f for f in fps if f is not None])
DE = np.array([d for d in drows if d is not None], dtype=float)
print(f"usable drugs={len(drugs)}  FP={FP.shape}  desc={DE.shape}")
print(f"unique Bemis-Murcko scaffolds={drugs['scaffold'].nunique()} "
      f"(singletons={ (drugs['scaffold'].value_counts()==1).sum() })")
print("top scaffolds:\n", drugs["scaffold"].value_counts().head(5).to_string())

meta_cols = ["prestwick_ID","chemical_name","drug_class","n_hit"]
scols = [c for c in pv.columns if c not in meta_cols]
P = pv.set_index("prestwick_ID")[scols].apply(pd.to_numeric, errors="coerce")
P = P.loc[drugs["prestwick_ID"]]
long = P.stack().rename("pval").reset_index()
long.columns = ["prestwick_ID","strain_col","pval"]
n_before = len(long)
long = long[long["pval"].notna()].reset_index(drop=True)
print(f"dropped {n_before-len(long)} pairs with missing p-value "
      f"({100*(n_before-len(long))/n_before:.3f}%)")
long = long.merge(strains[["col","NT","Gram stain","Phylum","Species"]],
                  left_on="strain_col", right_on="col", how="left")
print(f"\npairs (non-missing) = {len(long)}  of {len(drugs)*len(scols)} possible "
      f"(dropped {len(drugs)*len(scols)-len(long)} missing)")
for thr in (0.01,0.05,0.1):
    print(f"  FDR<{thr}: positives={ (long['pval']<thr).sum() } "
          f"({100*(long['pval']<thr).mean():.2f}%)")

np.save(f"{OUT}/fp.npy", FP); np.save(f"{OUT}/desc.npy", DE)
drugs.to_pickle(f"{OUT}/drugs.pkl"); long.to_pickle(f"{OUT}/pairs.pkl")
pd.Series(list(DESCS.keys())).to_pickle(f"{OUT}/desc_names.pkl")
