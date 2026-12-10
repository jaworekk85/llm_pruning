# Status — 2026-12-10

Main paper: ICML 2027 or IJCAI 2027 (undecided). UCT on hold (not closed); Waikato
independent (strategy §Venues). Side, blocked time only: ICCV, `docs/projects/iccv2027.md`.

## Current state

Phase 1 done; 7B dense + exploratory Wanda validation screens (below); no test/confirmation.

## Verified

- Server env (2026-12-05): torch 2.6.0+cu124, transformers 5.26.0; 389 tests pass; GPU 0 BF16.
- New (2026-12-10): SparseGPT (`sparsegpt.py`), layer-band budget reallocation (`band_sparsities`),
  screen `pruner`/`layer_bands`; alias-set answers + blank policies; SOCRATES importer.
- New generic tool: component-protected Wanda with per-matrix matched budgets and
  random/layer-cost-matched controls, plus discovery-only answer-loss probes that select
  components to protect, and a validation protected-composition screen
  (`docs/protected_pruning.md`). None has run on a pretrained model.
- Lookup→lookup / lookup→add: 128 groups/split, 7680 records/family; items/filler knobs untested.

## Next task

Server runs (7B a09a354, validation, exploratory): full log `docs/projects/icml2027_results.md`.
Keep .4, composed vs staged chain, extra damage beyond dense margin (matched): lookup v1
+.12-.22; lookup_add (direct_b) +.22-.41 (composed .16-.27 vs staged .52-.74); filler24 and
items8 +.19-.45; items16 at floor (dense composed .27). Dense composed gap grows with
difficulty (v1 .96, filler24 .79, items8 .69) while A/B/staged stay >= .95.
Errors echo the intermediate; fragile items have a low dense composed margin.
Localization (keep .4): no single layer repairs composed; layers 11, 18 help; logit lens:
final overtakes intermediate at layers 22-24 dense, often not after pruning.
Scaling: 3B lookup keep .5 composed .31-.40 vs staged .85-.95 (+.44-.52 beyond margin);
1.5B and add-3B at floor. Protected screen (16 discovery components, kv-ignore): no mitigation
(composed = plain Wanda, both families). Running (queue g, ~10 h): layer-band sweep at keep .4
and SparseGPT grid, both families; then (queue h) SOCRATES dense discovery competence.
Planned: Llama-3.1-8B (needs HF token), quantization screen adapter; test last.

SOCRATES: imported (7,057 episodes, fact-component splits), `docs/factual_composition_design.md` §9.
ICCV side (Qwen2-VL-2B, exploratory): quantization (RTN/AWQ 3-bit) hurts binding, not controls, on
synthetic and real images; pruning only on synthetic; matched noise not. `docs/projects/iccv2027.md`.
Limits: exploratory uncertainty/point flags; context use ≠ factual storage;
masks ≠ physical compression; targeted restoration and confirmation analysis pending.
