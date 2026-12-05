# Status — 2026-12-05

Main paper: ICML 2027 or IJCAI 2027 (undecided). UCT on hold (not closed); Waikato
independent (strategy §Venues). Side, blocked time only: ICCV, `docs/projects/iccv2027.md`.

## Current state

Phase 1 engineering complete; 7B dense + exploratory Wanda validation screen run (below);
no test result, confirmed effect or frozen protocol.

## Verified

- Server env (2026-12-05): torch 2.6.0+cu124, transformers 5.26.0; 367 tests pass; GPU 0 BF16.
- New generic tool: component-protected Wanda with per-matrix matched budgets and
  random/layer-cost-matched controls, plus discovery-only answer-loss probes that select
  components to protect, and a validation protected-composition screen
  (`docs/protected_pruning.md`). None has run on a pretrained model.
- Lookup→lookup / lookup→add: 128 groups/split, 7680 records/family; items/filler knobs untested.

## Next task

Server (`docs/server_handoff.md`): env, data, 7B a09a354, token audit done.
Wanda val 128 (12-05, exploratory, unadjusted; 2 modes x 3 seeds): keep .9/.75 ~dense; keep .5
composed .88-.93 vs staged .98-1.0; keep .4 (`..._wanda_harsh_128_001`) A/B/staged .95-1.0,
composed .76-.80, oracle .13-.21; keep .3 collapses (malformed up to .95). Margin control
(`lookup_server_margin_analysis[_harsh]_128_001`): margins overlap (.945); matched composed-
staged extra damage persists (.5: +.04-.10; .4: +.12-.22, all CI>0). Oracle has lowest dense
margin (13.9 vs 17.7) and errors echo the intermediate. Ridge-logistic adjusted column is
unreliable (near-separation; e.g. -5.4 where raw 0): fix before any confirmation.
lookup_add dense (`add_server_128_001_dense`): B .56, staged .56 -> gate fails, no grid;
B errors are wrong sums on 'Given an input of N units, what is k plus that input?'.
Next: decide B prompt fix for lookup_add; fix adjusted model; plan test/confirmation protocol.
Local 3B dense (12-02, val 128): composed .73 vs A/B/staged >=.95 -> fails .90 gate.
7B dense val 128 (`lookup_server_validation_128_001_dense`): A .98, B 1.0, composed .96,
staged/oracle .98, malformed 0; passes .90 gate.

Factual closed-book track (SOCRATES): design only, `docs/factual_composition_design.md`.
ICCV side (Qwen2-VL-2B, exploratory): quantization (RTN/AWQ 3-bit) hurts binding, not controls, on
synthetic and real images; pruning only on synthetic; matched noise not. `docs/projects/iccv2027.md`.
Limits: exploratory uncertainty/point flags; context use ≠ factual storage;
masks ≠ physical compression; targeted restoration and confirmation analysis pending.
