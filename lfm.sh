#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

for preset in baseline numerical categorical tfidf; do
  python feats.py --model latent --preset "$preset"
  python train.py --model latent --feat-dir "features/latent/$preset"
done
