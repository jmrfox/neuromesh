#!/bin/sh
# One process per config, 300 s cap each (the regularizer can stall on over-split input).
cd "$(dirname "$0")/.."
for c in "$@"; do
  timeout 300 uv run python spike/run_experiments.py "$c" 2>&1 | grep -v -i warning | grep -v "^feature timings" | cut -c1-1300
  [ "${PIPESTATUS:-0}" ] ; echo "== $c exit done"
done
