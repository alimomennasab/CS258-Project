#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

for preset in baseline numerical categorical tfidf; do
  python feats.py --model svdpp --preset "$preset"
  python train.py --model svdpp --feat-dir "features/svdpp/$preset"
done
