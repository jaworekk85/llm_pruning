# Status — 2026-12-17

Main paper: ICML 2027 or IJCAI 2027 (undecided). UCT on hold (not closed); Waikato
independent (strategy §Venues). Side, blocked time only: ICCV, `docs/projects/iccv2027.md`.

## Current state
TEST CONFIRMED (2026-12-18, frozen protocol): 8/8 primary claims (extra composition damage x5,
back-patching repair x3). Closed-book secondary did not replicate. `icml2027_results.md` §Confirmation. PLGrid 14B/32B package: `docs/plgrid_handoff.md`.

## Verified

- Server env (2026-12-05): torch 2.6.0+cu124, transformers 5.26.0; 399 tests pass; GPU 0 BF16.
- New (2026-12-10): SparseGPT (`sparsegpt.py`), layer-band budget reallocation (`band_sparsities`),
  screen `pruner`/`layer_bands`; alias-set answers + blank policies; SOCRATES importer.
- Component-protected Wanda + discovery probes (`docs/protected_pruning.md`); alias-set margins
  with shared-prompt KV scoring (`answer_margins.py`).

## Next task

Server runs (7B a09a354, validation, exploratory): full log `docs/projects/icml2027_results.md`.
Keep .4, composed vs staged chain, extra damage beyond dense margin (matched): lookup v1
+.12-.22; lookup_add (direct_b) +.22-.41 (composed .16-.27 vs staged .52-.74); filler24 and
items8 +.19-.45; items16 at floor (dense composed .27). Dense composed gap grows with
difficulty (v1 .96, filler24 .79, items8 .69) while A/B/staged stay >= .95.
Errors echo the intermediate; fragile items: low dense margin. Localization: no single layer
repairs composed; logit lens: final overtakes intermediate late (22-24), often not after pruning.
Scaling: 3B lookup keep .5 composed .31-.40 vs staged .85-.95 (+.44-.52 beyond margin);
1.5B and add-3B at floor. Protected screen (16 discovery components, kv-ignore): no mitigation
(composed = plain Wanda, both families); layer-band reallocation hurts. SparseGPT: lookup effect
only at keep .2 (+.24-.39 beyond margin); lookup_add breaks B first. Quantization 3-bit (RTN,
AWQ, matched noise): composed far below staged. Llama-3.1-8B (2nd family): lookup curve
keep .8 ~0, .7 +.15-.19, .6 +.33-.35 beyond margin; lookup_add (system-message policy) .7/.6
+.42-.60. Closed-book 7B (alias-set margins): keep .4 Wanda and AWQ 3-bit +.06-.14 beyond margin in
geography v2 and Celebrities (CIs > 0); keep .5 / 4-bit ~0. Weaker than context tasks. Llama
localization: composed readout lost in last layers; Llama geography: no effect. Back-patching: one mean later-layer state repairs pruned composition
(add .41 -> .96; same-layer null; task-dependent); discovery vectors transfer. AWQ 3-bit: partial
(Llama lookup yes, Qwen weak); 4-bit Llama add repaired 51-60%. Random/shuffled/same-layer
controls null or destructive. Next: venue decision, paper, PLGrid 14B/32B.
ICCV side (Qwen2-VL-2B): 3-bit quantization hurts binding, not controls. `docs/projects/iccv2027.md`.
Limits: exploratory flags; context use ≠ factual storage; masks ≠ physical compression.
