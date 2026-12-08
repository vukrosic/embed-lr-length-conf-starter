#!/bin/sh
# Main protocol: grid.jsonl (12 runs of 3-8 s each on one CPU core). Vocabulary 1,024, warmup 5% of steps,
# embedding rate 0.01/0.04/0.16/0.64 at 25, 50 and 100 steps: at 25 steps 0.16 loses 0.08 to 0.04, at 100 steps
# the two tie, and 0.64 costs 0.21 above the best of the four at 25 steps but 0.03 at 100 steps.
set -e
cd "$(dirname "$0")"
[ -d data/fineweb_v1024 ] || python3 -I testbed/prepare_data.py --vocab 1024
rm -f runs/repro.jsonl
python3 analysis/run_grid.py grid.jsonl runs/repro.jsonl
python3 analysis/check_repro.py grid.jsonl runs/repro.jsonl
