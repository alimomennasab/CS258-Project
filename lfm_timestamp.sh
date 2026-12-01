#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
LOG=logs/lfm_timestamp.log

{
  for preset in baseline numerical categorical tfidf; do
    echo "======== time $preset ========"
    python feats.py --model time --preset "$preset"
    python train.py --model time --feat-dir "features/time/$preset"
  done
  echo "======== results ========"
  python -c "
import json
from pathlib import Path
print('preset       val MSE   test MSE  epoch  extra')
for p in ['baseline','numerical','categorical','tfidf']:
    d = json.loads(Path('features/time', p, 'train_log.json').read_text())
    print(f\"{p:12} {d['best_val_mse']:.4f}    {d['test_mse']:.4f}   {d['best_epoch']:5}  {d.get('n_extra',0)}\")
"
} 2>&1 | tee "$LOG"
echo "wrote $LOG"
