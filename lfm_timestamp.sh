#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

for preset in baseline numerical categorical tfidf; do
  python feats.py --model time --preset "$preset"
  python train.py --model time --feat-dir "features/time/$preset"
done
