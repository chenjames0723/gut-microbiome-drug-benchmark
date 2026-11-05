import sys, time, json, warnings; warnings.filterwarnings("ignore")
import pandas as pd, urllib.request, urllib.parse

OUT = sys.argv[1]
lib = pd.read_pickle(f"{OUT}/library.pkl")
cids = sorted(set(int(c) for c in lib["cid"].dropna()))
print(f"unique CIDs to resolve: {len(cids)}")

BASE = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{}/property/CanonicalSMILES,MolecularFormula/JSON"
rows, failed = [], []
CH = 100
for i in range(0, len(cids), CH):
    chunk = cids[i:i+CH]
    url = BASE.format(",".join(map(str, chunk)))
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=90) as r:
                js = json.loads(r.read().decode())
            got = js["PropertyTable"]["Properties"]
            rows.extend(got)
            back = {p["CID"] for p in got}
            failed.extend([c for c in chunk if c not in back])
            break
        except Exception as e:
            if attempt == 3:
                print(f"  chunk {i} FAILED after retries: {type(e).__name__} {e}")
                failed.extend(chunk)
            else:
                time.sleep(3 * (attempt + 1))
    time.sleep(0.3)
    if (i // CH) % 3 == 0:
        print(f"  ...{min(i+CH,len(cids))}/{len(cids)} resolved={len(rows)}")

sm = pd.DataFrame(rows).rename(columns={"CID": "cid"})
print(f"\nresolved {len(sm)} / {len(cids)} CIDs; failures: {len(failed)}")
if failed: print("failed CIDs:", failed[:40])
sm.to_pickle(f"{OUT}/smiles.pkl")
print(sm.head(3).to_string())
