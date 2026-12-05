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
- 7B token audit passed locally and on server (rev a09a354; same tokenizer as 3B).

## Next task

Server (`docs/server_handoff.md`): env, data, 7B a09a354, token audit, dense 8/128 done.
Wanda smoke `..._wanda_8_002` ok. Grid `lookup_server_wanda_128_001` (val 128, 12-05, exploratory):
keep .9/.75 ~dense; keep .5: A/B/staged .97-1.0, composed .88-.93 (dense .96), damage .03-.08,
composed-staged CI>0 in 4/6 (unadjusted), but composed-oracle ~0: oracle also falls (.88-.92);
~90% of composed and 100% of oracle errors output the intermediate code. Seed 23 weakest.
Next: decide whether oracle-parallel drop changes the claim before protected/answer-margin runs.
Local 3B dense (12-02, val 128, `..._local3b_128.json`): A .95, B .97, staged .95, oracle .96,
composed .73 -> fails .90 gate; errors mostly the intermediate (111/155).
Discovery plain vs answer_cue_v1: composed .76 vs .79 (noise); wording does not close the gap.
7B dense 128 val (`lookup_server_validation_128_001_dense`): A .98, B 1.0, composed .96, staged
.98, oracle .98, malformed 0; passes .90 point gate; probes both-correct .90-.95.
Novelty 12-02: dense answer-margin control required; tools implemented, unrun.

Factual closed-book track (SOCRATES): design only, `docs/factual_composition_design.md`.
ICCV side (Qwen2-VL-2B, exploratory): quantization (RTN/AWQ 3-bit) hurts binding, not controls, on
synthetic and real images; pruning only on synthetic; matched noise not. `docs/projects/iccv2027.md`.
Limits: exploratory uncertainty/point flags; context use ≠ factual storage;
masks ≠ physical compression; targeted restoration and confirmation analysis pending.
