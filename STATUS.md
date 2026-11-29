# Status — 2026-11-28

Main paper: ICML 2027 or IJCAI 2027 (undecided).
UCT collaboration on hold (not closed); Waikato independent. See strategy §Venues.

## Current state

Phase 1 engineering complete; benchmark scientific acceptance pending.
No pretrained research run, confirmed compression effect or test-set result.
Available: linked integer generation, staged/oracle controls, reference-only
analysis, complete behavioral-probe groups, Wanda and frozen-protocol checks.
Other framework tools: `docs/code_map.md`; task design: `docs/composition_benchmark_design.md`.

## Verified

- Last code verification (2026-11-29): 330 tests passed offline on CPU; tiny models only.
- New generic tool: component-protected Wanda with per-matrix matched budgets and
  random/layer-cost-matched controls, plus discovery-only answer-loss probes that select
  components to protect, and a validation protected-composition screen
  (`docs/protected_pruning.md`). None has run on a pretrained model.
- Lookup→lookup / lookup→add: 128 source groups/split each, 7680 records/family; new
  difficulty knobs items/filler (paired levels, v1 bytes unchanged), untested on models.
- Both preflights passed; first screen uses 8 reference groups plus probes (40 episodes).
- 7B token audit passed (tokenizer only, rev a09a354; same tokenizer as 3B); competence unvalidated.
- Documentation cleanup preserves previous versions in Git; code, data and results unchanged.

## Next task

On the GPU server follow `docs/server_handoff.md`: environment, ignored-data rebuild,
pin/cache model+tokenizer, then `--baseline-only`. Review dense answers/probes before
expanding validation or running the pruning grid. No large run without explicit scope.
Local pilot (RTX 4070 8 GB, 2026-11-29): data rebuilt (LF hashes match), Qwen2.5-3B
pinned/cached, config `composition_lookup_local3b_8.json` validated; run `--baseline-only`
when the shared GPU is free. 3B is a pilot, not the target 7–8B model.

Factual closed-book track (SOCRATES): design only, `docs/factual_composition_design.md`.
Limits: exploratory uncertainty/point flags; context use ≠ factual storage;
masks ≠ physical compression; targeted restoration and confirmation analysis pending.
