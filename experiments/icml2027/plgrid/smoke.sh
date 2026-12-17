#!/bin/bash
# Smoke test on the cluster (about 0.5-1 GPU-hour for 14B): unit tests, dense + Wanda keep .5 screen on 8 discovery
# groups, one back-patching gap. Usage: submit.sh 2 smoke14 experiments/icml2027/plgrid/smoke.sh qwen14b
set -euo pipefail
m=${1:-qwen14b}; P=configs/experiments/icml2027/plgrid; S=experiments/icml2027; tag=$(date +%Y%m%d_%H%M%S)
python -m pytest -q -x
python $S/run_composition_screen.py --config $P/${m}_lookup_smoke_discovery.json --baseline-only
python $S/run_composition_screen.py --config $P/${m}_lookup_smoke_discovery.json
python $S/run_composition_backpatch.py --config $P/${m}_lookup_smoke_discovery.json \
    --experiment-name ${m}_lookup_smoke_backpatch_$tag --retained 0.5 --gaps 8 --stride 8 --control-gap 8
