#!/bin/bash
# Wait until HH:MM (default 18:00 local), then download compress/infra/fp archives and extract one trace each.
cd "$(dirname "$0")/.." || exit 1
target=$(date -j -f "%Y-%m-%d %H:%M:%S" "$(date +%Y-%m-%d) ${1:-18:00}:00" +%s)
now=$(date +%s)
[ "$target" -gt "$now" ] && sleep $((target - now))
cd data/raw || exit 1
for p in "compress 1YDfitnG4bRX2nOFh5X4o0QePAF8vZCg_" "fp 1TA1n-6U2aoBUoPpCEGyberAKYIYhi3I3" "infra 15lDyv-PH_bfnPXweIHwS97ZATX_T94hj"; do
  set -- $p
  ../../.venv/bin/gdown "https://drive.google.com/uc?id=$2" -O "$1.tar.xz" -q || { echo "FAILED $1"; continue; }
  f=$(tar -tf "$1.tar.xz" | grep '_trace.gz$' | head -1)
  tar -xf "$1.tar.xz" "$f" && echo "extracted $f"
done
echo DONE
