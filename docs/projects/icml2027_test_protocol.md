# ICML 2027 confirmation protocol (test split), 7–8B models

**Status: approved and frozen 2026-12-17 (commit 39056f8); test run done 2026-12-18 (26 jobs, all exit 0).
Results: `results/confirm_analysis_test_001/`, summarized in `icml2027_results.md` §Confirmation.**
Owner of this topic: this file. Results go to `icml2027_results.md` once the run is done.

## Principles

- Every setting below was chosen on discovery/validation only (`icml2027_results.md`). Nothing gets chosen on test.
- One shot. The test runs once, with exactly the frozen settings, and every claim is reported, positive or not.
- Code enforces the freeze:
  - the screen and margin runs refuse a test config whose `config.protocol()` differs from the frozen file;
  - back-patching refuses test unless pairs, retained fraction, seeds, discovery vector configs, batch size and the
    SHA-256 of its code match the frozen file;
  - vectors are never estimated on test.
- Deviations: a crash is rerun with the identical command (new `_00N` suffix). If a bug turns up after test is
  opened, it is fixed, and both results are reported as a deviation. No other changes are allowed.

## Data and models

- Test split; 128 reference source groups per family (cap `max_eval_source_groups`); reference episodes only.
- Families: controlled `lookup` v1, controlled `add_directb` (lookup_add) v1, closed-book geography v2 and Celebrities.
- Models:
  - Qwen2.5-7B-Instruct @ a09a354;
  - Llama-3.1-8B-Instruct @ 0e9e39f.
- Prompt policies are those of the validation configs.
- Compression:
  - Wanda with composed-calibration masks, seeds 11/23/37;
  - AWQ 3-bit, group size 128, calibration seeds 11/23/37.
- Configs: `configs/experiments/icml2027/test_protocol/{name}_{validation,test}.json`. Each validation twin has the
  same settings as its test config and is the file the freeze reads.

## Claim types

- **H (extra composition damage).**
  - Per episode: damage = dense correct − compressed correct.
  - Target: the composed prompt, binned by its dense margin. Reference: the staged chain, binned by the smaller of
    its dense A/B margins.
  - Statistic: margin-matched difference (composed − staged damage) inside the frozen bins, averaged over the three
    mask seeds.
  - Bin edges are frozen from the validation analyses listed in `confirmation_plan.json`.
- **R (repair by back-patching).**
  - Setting: compressed model, composed prompt, layer pair T←S frozen on validation.
  - Statistic: paired gain in correctness of the patch over the baseline patch, averaged over the three seeds.
  - The patch vector is the mean state estimated on **discovery** (`heldout_mean_state`).
  - Baseline: the mean state of the target layer itself over the evaluated prompts (`mean_state_same_layer`). This tests "a later-layer state
    repairs", not "any intervention repairs".
- **Test.**
  - One-sided pooled cluster bootstrap: clusters are source groups, resampled jointly across seeds; 10000 draws;
    p = (1 + #draws ≤ 0) / (1 + draws).
  - Holm familywise correction at α = .05 over the primary family only.
  - Secondary claims are reported with unadjusted p and labelled secondary.
- Code: `src/llm_pruning/confirmation.py`, `experiments/icml2027/analyze_composition_confirmation.py`.

## Primary family (Holm, 8 claims)

| id | model | task | compression | validation estimate (per seed) |
|---|---|---|---|---|
| H qwen7b_lookup_wanda04 | Qwen 7B | lookup | Wanda keep .4 | +.21 / +.22 / +.21 |
| H qwen7b_add_wanda04 | Qwen 7B | lookup_add | Wanda keep .4 | +.39 / +.41 / +.33 |
| H llama8b_lookup_wanda06 | Llama 8B | lookup | Wanda keep .6 | +.33 / +.35 / +.34 |
| H llama8b_add_wanda07 | Llama 8B | lookup_add (system policy) | Wanda keep .7 | +.55 / +.58 / +.49 |
| H qwen7b_lookup_awq3 | Qwen 7B | lookup | AWQ 3-bit | +.37 / +.29 / +.23 |
| R llama8b_add_wanda07 | Llama 8B | lookup_add, pair 10←16 | Wanda keep .7 | .97 vs .40 (s23) |
| R qwen7b_lookup_wanda04 | Qwen 7B | lookup, pair 14←20 | Wanda keep .4 | .88 vs .76 (s23) |
| R llama8b_lookup_wanda06 | Llama 8B | lookup, pair 4←12 | Wanda keep .6 | .67 vs .56 (s23) |

## Secondary (reported, not part of the familywise claim)

- H for three more settings:
  - Qwen lookup_add, AWQ 3-bit (validation +.10–.15);
  - geography v2, Qwen, Wanda keep .4 (+.07–.11);
  - Celebrities, Qwen, Wanda keep .4 (+.13–.14).
- R variants, each per back-patching setting:
  - foreign-task discovery vector vs same-layer mean;
  - held-out vector vs no patch;
  - same-episode B-prompt state vs same-layer mean;
  - held-out vector vs norm-matched random direction;
  - held-out vector vs dimension-shuffled mean.
- Descriptive only (from the same runs): A, B, staged and oracle damage; error types (intermediate echo); raw
  contrasts.

## Not in this protocol

- Mixed calibration, keep .3/.5, AWQ 2/4-bit, RTN and noise, SparseGPT, Llama AWQ: validation-only, described as such.
- Llama closed-book: no composition-specific effect on validation, so it is reported from validation only.
- Larger models (Qwen2.5-14B/32B, PLGrid): a separate discovery → validation → frozen section, added to this file
  before their test is opened (`docs/plgrid_handoff.md`).

## Procedure

1. The user approves this file. Commit.
2. `bash experiments/icml2027/freeze_test_protocol.sh`. It writes `test_protocol/frozen/` (screen protocols,
   back-patching protocols and a manifest with the commit and SHA-256 of every config and of the plan). It refuses a
   dirty tree or an existing freeze. Commit the frozen files.
3. In tmux on GPU 0, run `bash experiments/icml2027/run_test_protocol.sh`. The script refuses to start if the freeze
   is uncommitted. It runs 8 screens, 8 margin runs, 9 back-patching runs and the confirmation analysis.
   Expected time is about 7–8 h.
4. Results go to `results/confirm_analysis_test_001/` (`confirmation.json`, `summary.md`). Log them in
   `icml2027_results.md`.
