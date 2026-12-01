#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
LOG=logs/svd.log

{
  echo "======== svdpp baseline ========"
  python feats.py --model svdpp --preset baseline
  python train.py --model svdpp --feat-dir features/svdpp/baseline

  echo "======== svdpp numerical ========"
  python feats.py --model svdpp --preset numerical
  python train.py --model svdpp --feat-dir features/svdpp/numerical

  echo "======== svdpp categorical ========"
  python feats.py --model svdpp --preset categorical
  python train.py --model svdpp --feat-dir features/svdpp/categorical

  echo "======== svdpp tfidf ========"
  python feats.py --model svdpp --preset tfidf
  python train.py --model svdpp --feat-dir features/svdpp/tfidf

  echo "======== results ========"
  python -c "
import json
from pathlib import Path
print('preset       val MSE   test MSE  epoch  extra')
for p in ['baseline','numerical','categorical','tfidf']:
    d = json.loads(Path('features/svdpp', p, 'train_log.json').read_text())
    print(f\"{p:12} {d['best_val_mse']:.4f}    {d['test_mse']:.4f}   {d['best_epoch']:5}  {d.get('n_extra',0)}\")
"
} 2>&1 | tee "$LOG"
echo "wrote $LOG"
