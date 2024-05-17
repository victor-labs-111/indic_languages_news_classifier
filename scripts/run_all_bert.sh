#!/usr/bin/env bash
# All neural runs used in the README (~2.5 h on a 2-core CPU).
set -euo pipefail
cd "$(dirname "$0")/.."

for seed in 0 1 2; do
  for lang in ta hi; do
    for budget in 100 400; do
      python run_bert.py mono --lang "$lang" --budget "$budget" --seed "$seed"
    done
  done
done

for seed in 0 1 2; do
  python run_bert.py transfer --seed "$seed"
done

for seed in 0 1 2; do
  python run_bert.py joint --budget 100 --seed "$seed"
done
