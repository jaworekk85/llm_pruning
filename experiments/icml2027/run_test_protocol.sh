#!/usr/bin/env bash
# ICML 2027 confirmation run on the TEST split. Only after the protocol is approved, frozen and committed.
# Run in tmux on GPU 0: tmux new -d -s confirm 'bash experiments/icml2027/run_test_protocol.sh'
cd "$(dirname "$0")/../.." || exit 1
. .venv/bin/activate
. experiments/icml2027/test_protocol_specs.sh
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4
L=results/logs; Q=$L/confirm_test_queue.log
[ -f $F/freeze_manifest.json ] && git diff --quiet HEAD -- $P && [ -z "$(git ls-files --others $P)" ] \
    || { echo "Protocol not frozen and committed"; exit 1; }
run() { local job=$1; shift; echo "$(date '+%F %T') START $job" >> $Q; "$@" > $L/$job.log 2>&1
        local rc=$?; echo "EXIT=$rc" >> $L/$job.log; echo "$(date '+%F %T') END $job EXIT=$rc" >> $Q; }
for name in $SCREENS; do
    run confirm_${name}_test_001 python $S/run_composition_screen.py --config $P/${name}_test.json
    run confirm_${name}_margins_test_001 python $S/compute_composition_margins.py --config $P/${name}_test.json \
        --experiment-name confirm_${name}_margins_test_001
done
while IFS='|' read -r name keep pair own foreign; do
    for seed in $SEEDS; do
        job=confirm_${name}_backpatch_test_s${seed}_001
        run $job python $S/run_composition_backpatch.py --config $P/${name}_test.json --experiment-name $job \
            --mode composed --seed $seed --retained $keep --pairs $pair --vector-config $C/$own.json \
            --foreign-vector-config $C/$foreign.json --backpatch-protocol $F/${name}_backpatch.json
    done
done <<< "$BACKPATCH"
run confirm_analysis_test_001 python $S/analyze_composition_confirmation.py --plan $P/confirmation_plan.json \
    --experiment-name confirm_analysis_test_001
echo "$(date '+%F %T') QUEUE DONE" >> $Q
