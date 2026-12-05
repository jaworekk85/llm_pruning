# Status — 2026-12-04

Main paper: ICML 2027 or IJCAI 2027 (undecided). UCT on hold (not closed); Waikato
independent (strategy §Venues). Side, blocked time only: ICCV, `docs/projects/iccv2027.md`.

## Current state

Phase 1 engineering complete; benchmark acceptance pending; no pruning run, effect or test result.
Available: linked integer generation, staged/oracle controls, reference-only
analysis, complete behavioral-probe groups, Wanda and frozen-protocol checks.

## Verified

- Server env (2026-12-05): torch 2.6.0+cu124, transformers 5.26.0; 366 tests passed; GPU 0 BF16 OK.
- New generic tool: component-protected Wanda with per-matrix matched budgets and
  random/layer-cost-matched controls, plus discovery-only answer-loss probes that select
  components to protect, and a validation protected-composition screen
  (`docs/protected_pruning.md`). None has run on a pretrained model.
- Lookup→lookup / lookup→add: 128 source groups/split each, 7680 records/family; new
  difficulty knobs items/filler (paired levels, v1 bytes unchanged), untested on models.
- 7B token audit passed (tokenizer only, rev a09a354; same tokenizer as 3B); competence unvalidated.

## Next task

Server (`docs/server_handoff.md`): env+data done, 7B cached at a09a354, token audit passed;
Dense 8/128-group runs done (below). Scope the pruning grid with the user before running.
Local 3B dense baseline (2026-12-02, validation, 128 groups, `..._local3b_128.json`):
A .95, B .97, staged .95, oracle .96, composed .73 -> fails the .90 gate; no pruning run.
Composed errors mostly stop at the intermediate (111/155; rows 34% vs sentences 14%).
Discovery plain vs answer_cue_v1: composed .76 vs .79 (noise); wording does not close the gap.
7B server dense, 128 val groups (`lookup_server_validation_128_001_dense`, 2026-12-05): A .98,
B 1.0, composed .96, staged .98, oracle .98, malformed 0; passes .90 point gate; 4/5 composed
errors = intermediate code. Probes both-correct .90-.95. Eval 326 s. Next: scope Wanda screen.
Novelty refresh 2026-12-02: dense answer-margin control required; tools implemented, unrun.

Factual closed-book track (SOCRATES): design only, `docs/factual_composition_design.md`.
ICCV side (Qwen2-VL-2B, exploratory): quantization (RTN/AWQ 3-bit) hurts binding, not controls, on
synthetic and real images; pruning only on synthetic; matched noise not. `docs/projects/iccv2027.md`.
Limits: exploratory uncertainty/point flags; context use ≠ factual storage;
masks ≠ physical compression; targeted restoration and confirmation analysis pending.
