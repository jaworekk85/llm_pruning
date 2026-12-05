# Status — 2026-12-05

Main paper: ICML 2027 or IJCAI 2027 (undecided). UCT on hold (not closed); Waikato
independent (strategy §Venues). Side, blocked time only: ICCV, `docs/projects/iccv2027.md`.

## Current state

Phase 1 done; 7B dense + exploratory Wanda validation screens (below); no test/confirmation.

## Verified

- Server env (2026-12-05): torch 2.6.0+cu124, transformers 5.26.0; 367 tests pass; GPU 0 BF16.
- New generic tool: component-protected Wanda with per-matrix matched budgets and
  random/layer-cost-matched controls, plus discovery-only answer-loss probes that select
  components to protect, and a validation protected-composition screen
  (`docs/protected_pruning.md`). None has run on a pretrained model.
- Lookup→lookup / lookup→add: 128 groups/split, 7680 records/family; items/filler knobs untested.

## Next task

Server runs (7B a09a354, validation, exploratory): full log `docs/projects/icml2027_results.md`.
lookup 7B dense: A .98, B 1.0, composed .96. Wanda keep .4 (2 modes x 3 seeds): A/B/staged
>= .95, composed .76-.80, oracle .13-.21; margin-matched extra composed damage +.12-.22
(keep .5: +.04-.10). Errors echo the intermediate; fragility is item-level, predicted by dense
composed margin, not by layout/position features. Adjusted model now Firth (old ridge unreliable).
lookup_add: B wording failed (.56); `direct_b_v1` B .99, composed .93; grid + margins running
(queue `results/logs/queue_2026-12-05b.sh`, tmux `queueb`).
Difficulty sweep queued after it (tmux `queuec`: filler24, items8, items16; fixed v1 calibration).
Then localization (tmux `queued`: logit lens + per-layer restoration, keep .4, 2 conditions).
Next: read lookup_add grid, sweep and localization; then protected-pruning mitigation.
Test/confirmation last, after the paper protocol is frozen on validation.

Factual closed-book track (SOCRATES): design only, `docs/factual_composition_design.md`.
ICCV side (Qwen2-VL-2B, exploratory): quantization (RTN/AWQ 3-bit) hurts binding, not controls, on
synthetic and real images; pruning only on synthetic; matched noise not. `docs/projects/iccv2027.md`.
Limits: exploratory uncertainty/point flags; context use ≠ factual storage;
masks ≠ physical compression; targeted restoration and confirmation analysis pending.
