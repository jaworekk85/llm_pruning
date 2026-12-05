# ICML 2027 — server run log (exploratory, validation/discovery only)

Owner of: what was run on the GPU server, with which code/config/data, and what it showed.
Methods and contracts live elsewhere: [runner](icml2027.md), [benchmark](../composition_benchmark_design.md),
[validation plan](../composition_validation_plan.md). Current decision: [STATUS](../../STATUS.md).

**Artifacts.** `results/` is git-ignored: every run directory below (manifest, summary,
metrics, decisions) exists only on the server (`~/llm_pruning/results/`). This log is the
durable record. No test split has been opened; nothing here is a confirmed result.

**Code state.** Manifests written before the commit that adds this log record only
`dirty: true` (uncommitted configs/fixes); the "Code" column names the commit that
contains the code actually used. Later manifests also record changed paths and a diff hash.

## Setup (2026-12-05)

- Server: 2x L4 23 GB (GPU 0 only), driver 570 / CUDA 12.8. Env: Python 3.11.2,
  torch 2.6.0+cu124, transformers 5.26.0, tokenizers 0.23.3, numpy 2.4.6.
- Model: `Qwen/Qwen2.5-7B-Instruct` @ `a09a35458c702b33eeacc393d103063234e8bc28`, BF16,
  `tokenizer_chat_v1`, greedy, 16 new tokens, batch 4.
- Data (`--groups-per-split 128 --seed 2027 --namespace composition_v1 --items 4`):
  `composition_lookup_v1` sha `581e54ee…`, `composition_add_v1` sha `f352a146…` (both match
  the handoff), `composition_add_directb_v1` (`--question-style direct_b_v1`) sha `8a487896…`.
- Token audits (`lookup_server_token_audit_001`, `add_directb_token_audit_001`): all
  prompts fit (148–194 tokens), 0 answer-boundary failures.

## Runs

Accuracy is reference cases, validation, 128 source groups unless stated. "2x3" = calibration
modes {composed, mixed} x seeds {11, 23, 37}; 4096 discovery tokens per calibration.

| Run | Config | Code | Result |
|---|---|---|---|
| `lookup_server_validation_8_001_dense` | `composition_lookup_server_8` | 975c4c7 | 8 groups: A .875, B 1, composed 1; runtime check only |
| `lookup_server_validation_128_001_dense` | `composition_lookup_server_128` | 975c4c7 | A .98, B 1.0, composed .96, staged .98, oracle .98; malformed 0; probes both-correct .90–.95; eval 326 s |
| `lookup_server_wanda_8_001` | `composition_lookup_server_wanda_8` | 7957527 | **failed**: CUDA OOM in `count_nonzero` (4 GiB int64 temp on the embedding); fixed in b673320 |
| `lookup_server_wanda_8_002` | same, renamed | b673320 | 24 conditions ok; ~40 s prune + 20 s eval each; peak 15.4 GB |
| `lookup_server_wanda_128_001` | `composition_lookup_server_wanda_128` | b673320 | keep .9/.75 ≈ dense; keep .5 (2x3): A .97–.99, B 1, staged .98–1, composed .88–.93, oracle .88–.92 |
| `lookup_server_margins_128_001` | `composition_lookup_server_128` | ff9791b | dense median margin (nats): A 18.9, B 26.7, composed 17.7, oracle 13.9, weaker link 18.9; composed inside weaker-link range .945 |
| `lookup_server_wanda_harsh_128_001` | `composition_lookup_server_wanda_harsh_128` | ff9791b | keep .4 (2x3): A .95–.99, B .99–1, staged .95–1, **composed .76–.80**, oracle .13–.21, malformed 0; keep .3 collapses (malformed .19–.95) |
| `lookup_server_margin_analysis[_harsh]_firth_128_001` | analysis | a49cfb4 | margin-matched composed − staged damage: keep .5 +.04 to +.10 (CI>0 in 4/6), keep .4 +.12 to +.22 (6/6); Firth adjusted log-odds keep .4 +1.7 to +4.4 (sparse_events: chain has 0–5 failures) |
| `add_server_128_001_dense` | `composition_add_server_128` | ff9791b | A 1.0, **B .56**, staged .56, composed .93 → gate fails, grid skipped |
| `add_b_wording_probe_discovery_001` | script in `results/logs/` | a49cfb4 | discovery, dense: B as "Given an input of N units, what is k plus that input?" .45; "What is k plus N?" .99; composed .96 |
| `add_directb_server_128_001_dense` | `composition_add_directb_server_128` | 61a3c39 | A 1.0, B .99, staged 1.0, composed .93, oracle .98; probes .84–.91; passes gate |
| `lookup_server_errors_r04/r05_128_001` | `analyze_composition_errors.py` | commit adding this log | see below |

Superseded: `lookup_server_margin_analysis[_harsh]_128_001` used the ridge-adjusted model
(|log-odds| 5–8 under quasi-separation, e.g. −5.4 where raw was 0); use the `_firth_` runs.

## Observations (exploratory; hypothesis generation, not claims)

1. **Composed-specific damage beyond dense margin.** At keep .4 every constituent and the
   staged chain stay ≥ .95 while composed loses ~.18; matching on dense margin does not
   remove it. One validation split, unadjusted multiplicity, no frozen protocol.
2. **Oracle collapses** (.98 → .13–.21 at keep .4) although it is given the intermediate;
   pruned outputs echo that intermediate. Oracle has the lowest dense margin (13.9).
   Interpretation open: the oracle prompt (composed question + "The correct intermediate
   is N.") puts a salient competitor last.
3. **Dominant error = intermediate.** ~90% of composed and 100% of oracle errors at keep
   .5 output the intermediate code; same in the local 3B dense baseline.
4. **Fragility is item-level and bimodal.** At keep .4, 90/128 episodes never fail and 21
   fail in 5–6 of 6 conditions. Generator features (layout, target/value position, hop
   distance, number collisions) do not predict failure consistently; dense composed margin
   does (Firth log-odds/SD −0.85 at .4, −2.0 at .5). Fragile episodes have a lower composed
   margin (13.1 vs 16.7) but a higher weaker-link margin (18.9 vs 16.6): the dense model
   already finds composing these specific items harder than either hop (AUC of the
   composed−chain margin gap for fragile vs robust .71).
5. **Wording matters for constituents.** lookup_add B failed on phrasing, not arithmetic;
   `direct_b_v1` mirrors the composed wording. Composed (.93) now trails B/staged (≥ .99)
   in the dense model, like lookup at 3B; margin control is essential for this family.

## Open follow-ups

- lookup_add direct_b grid + margins (queue b, 2026-12-05).
- Difficulty sweep (queue c, after b; keep 1/.5/.4, 2x3): `composition_lookup_{filler24,items8,items16}_v1`
  (sha `4301781f…`, `78354430…`, `f029ff6e…`; median prompt 635/277/507 tokens; audits pass).
  Calibration fixed on `composition_lookup_v1` discovery via `calibration_dataset_path`, so masks
  equal the items4 grids; filler24 is paired item-by-item with v1. Margin bins frozen from the
  items4 Firth analysis.
- Localization (queue d, after c): `run_composition_localization.py` on lookup v1 keep .4
  (composed seed 11, mixed seed 23): logit lens final vs intermediate per layer (dense, pruned)
  and single-layer restoration sweep. Next step if a layer band stands out: protected pruning
  of that band vs random/layer-cost-matched protection at the same budget.
- Before any test run: freeze retained level(s), margin bins and multiplicity on validation.
