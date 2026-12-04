# Status — 2026-12-04

Main paper: ICML 2027 or IJCAI 2027 (undecided). UCT on hold (not closed); Waikato
independent (strategy §Venues). Side, blocked time only: ICCV, `docs/projects/iccv2027.md`.

## Current state

Phase 1 engineering complete; benchmark acceptance pending; no pruning run, effect or test result.
Available: linked integer generation, staged/oracle controls, reference-only
analysis, complete behavioral-probe groups, Wanda and frozen-protocol checks.

## Verified

- Last code verification (2026-12-04): 357 tests passed offline on CPU; tiny models only.
- New generic tool: component-protected Wanda with per-matrix matched budgets and
  random/layer-cost-matched controls, plus discovery-only answer-loss probes that select
  components to protect, and a validation protected-composition screen
  (`docs/protected_pruning.md`). None has run on a pretrained model.
- Lookup→lookup / lookup→add: 128 source groups/split each, 7680 records/family; new
  difficulty knobs items/filler (paired levels, v1 bytes unchanged), untested on models.
- 7B token audit passed (tokenizer only, rev a09a354; same tokenizer as 3B); competence unvalidated.

## Next task

On the GPU server follow `docs/server_handoff.md`: environment, ignored-data rebuild,
pin/cache model+tokenizer, then `--baseline-only`. Review dense answers/probes before
expanding validation or running the pruning grid. No large run without explicit scope.
Local 3B dense baseline (2026-12-02, validation, 128 groups, `..._local3b_128.json`):
A .95, B .97, staged .95, oracle .96, composed .73 -> fails the .90 gate; no pruning run.
Composed errors mostly stop at the intermediate code (111/155; rows layout 34% vs
sentences 14%). Discovery, `question_style` plain vs answer_cue_v1: composed .76 vs .79
(paired 4 vs 8 discordant; noise), staged .97/.98: wording does not close the gap.
Next: 7B on the server; report the dense gap per model. 3B is a pilot, not the target.
Novelty refresh 2026-12-02: dense answer-margin control required; tools implemented, unrun.

Factual closed-book track (SOCRATES): design only, `docs/factual_composition_design.md`.
ICCV side (Qwen2-VL-2B, validation, exploratory): language-decoder compression (Wanda, magnitude,
RTN 3-bit) cuts conjunction d'; real-image pairs: small, only RTN binding-specific. `docs/projects/iccv2027.md`.
Limits: exploratory uncertainty/point flags; context use ≠ factual storage;
masks ≠ physical compression; targeted restoration and confirmation analysis pending.
