#!/usr/bin/env bash
# Usage: bash src/00_download.sh data/raw
set -euo pipefail
RAW="${1:-data/raw}"
mkdir -p "$RAW"

# m3 = S1 drug library, m4 = S2 strains, m5 = S3 p-values
BASE="https://static-content.springer.com/esm/art%3A10.1038%2Fnature25979/MediaObjects"
for i in 3 4 5 6 7 8; do
  curl -fsSL -o "$RAW/m${i}.xlsx" \
    "${BASE}/41586_2018_BFnature25979_MOESM${i}_ESM.xlsx"
done

# figshare 4813882: per-replicate growth AUCs
curl -fsSL -o "$RAW/aucs.tsv" "https://ndownloader.figshare.com/files/9960184"

echo "Downloaded to $RAW:"; ls -la "$RAW"
