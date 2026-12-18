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
| `add_directb_server_128_001` (+ `_margins_`, `_margin_analysis_`) | `composition_add_directb_server_128` | 61a3c39 | keep .5: B .82–.87, staged .81–.87, composed .61–.68; keep .4: B .49–.74, staged .52–.74, **composed .16–.27**, oracle .27–.56. Dense margins: composed 13.5 vs weaker link 17.1, overlap .984. Matched extra damage keep .4 +.22 to +.41 (6/6 CI>0), keep .5 +.08 to +.15 (3/6); Firth keep .4 +1.5 to +2.1 (non-sparse, 33–62 chain failures) |
| `lookup_filler24_server_wanda_128_001` | `composition_lookup_filler24_server_wanda_128` | 46c7392 | dense composed **.79** (A .99, B/staged 1.0, oracle .91); keep .5 composed .41–.55, keep .4 .34–.41, staged ≥ .97; matched extra damage +.23 to +.43 (12/12 CI>0); composed margin 9.2 vs 16.4, overlap .867 |
| `lookup_items8_server_wanda_128_001` | `composition_lookup_items8_server_wanda_128` | 46c7392 | dense composed **.69** (A .95, B 1.0, oracle .88); keep .5 .45–.64, keep .4 .34–.47, staged ≥ .95; matched +.19 to +.45 (12/12 CI>0); overlap .867 |
| `lookup_items16_server_wanda_128_001` | `composition_lookup_items16_server_wanda_128` | 46c7392 | dense composed **.27** (A .98, B 1.0, oracle .68); keep .5 .15–.20, keep .4 .09–.16, staged .77–.98; matched ≈ 0 (floor: few dense-correct composed; overlap .680) |
| `lookup_server_localization_r04_{composed11,mixed23}_001` | harsh config, keep .4 | 46c7392 | single-layer restoration: no layer restores composed; layers 11 and 18 raise it to .85–.87 (recovery +.36 to +.47) in both conditions; restoring 16–17 lowers it to .51–.62 (dense layer in a pruned context). Logit lens: dense final answer overtakes the intermediate between layers 22 and 24 for B, composed and oracle; pruned: B still flips (.99), composed partly (.78–.85), oracle not (.04–.24) |
| `{lookup,add_directb}_server_probes_both16_001` | protected configs | 41e527c | discovery probes (heads + MLP/128, 16 groups): top-16 lookup = 5 layer-0 heads + heads in layers 11–17 + L2 MLP group 81; add = 6 layer-0 heads + heads in 4–23 + 2 MLP groups |
| `{lookup,add_directb}_server_protected_r04_128_001` | protected configs | 41e527c | **failed**: shared-KV protection of several layer-0 heads leaves too few unprotected `k_proj` weights at keep .4; rerun with `--shared-kv ignore` as `*_kvignore_128_002` (queue f, 2026-12-09) |
| `{lookup,add_directb}_qwen{1p5b,3b}_wanda_128_001` (+ margins, analysis) | `composition_*_qwen*_wanda_128` | 41e527c | dense composed: lookup 1.5B .53, 3B .73, 7B .96; add 1.5B .13, 3B .23, 7B .93. Keep .4 collapses both small models (staged ≤ .23). **lookup 3B keep .5: staged .85–.95, composed .31–.40, matched +.44 to +.52 (6/6 CI>0)**; 1.5B no composed-specific effect; add 3B at floor (dense composed .23) |
| `{lookup,add_directb}_server_protected_r04_kvignore_128_002` | `*_protected_kvignore_128`, `--shared-kv ignore` | 9302e99 | keep .4, composed calib, 3 seeds; mean composed: **lookup** plain .763, selected .766 (.70–.83), random .729, layer-cost-matched .741; **add** plain .216, selected .190, random .135, layer-cost-matched .183. Constituents unchanged. **No mitigation**: protecting 16 discovery-selected components does not beat plain Wanda; vs matched controls at most a few points (within seed spread) |

| `lookup_server_bands_r04_128_001` (+ margin analysis `_001`, run by hand) | `composition_lookup_server_bands_128` | 09289f8 | keep .4, composed calib, 3 seeds; mean composed: uniform .763; 4-layer band kept at .7 (others .65): 0-3 .32, 4-7 .59, 8-11 .72, 12-15 .55, 16-19 .53, 20-23 .50, 24-27 .34; staged ≥ .94 everywhere |
| `lookup_server_sparsegpt_128_001` (+ margin analysis `_001`, run by hand) | `composition_lookup_server_sparsegpt_128` | 09289f8 | SparseGPT keep .5/.4, composed + mixed, 3 seeds: composed .94–.97 vs staged .98–.99 (dense .96); margin-matched extra damage −.03 to +.04, all CIs cover 0 |
| `add_directb_server_bands_r04_128_001` (+ analysis `_002`) | `composition_add_directb_server_bands_128` | 09289f8 | keep .4: uniform composed .22 / B .69; every band profile lowers B and composed (B .12–.65, composed .00–.14) |
| `add_directb_server_sparsegpt_128_001` (+ analysis `_002`) | `composition_add_directb_server_sparsegpt_128` | 09289f8 | SparseGPT keep .5/.4: composed .89–.92 vs staged .92–.97 (dense .93); matched −.12 to 0 |
| `{lookup,add_directb}_server_sparsegpt_harsh_128_001` (+ analysis `_001`) | `*_server_sparsegpt_harsh_128` | d4b5d6c | lookup keep .3: composed .91–.96 ≈ staged; keep .2: composed .66–.73 vs staged .98–.99, A .92–.99, matched +.02 to +.39 (5/6 ≥ +.24). lookup_add keep .3/.2: composed ≈ staged (.80/.48), B is the bottleneck, matched −.19 to +.09 |
| `socrates_qwen7b_discovery_001_dense` | `socrates_qwen7b_discovery` | 1c848bb | 7B dense, discovery 2,824 episodes: A .055, B .136, composed .014, oracle .067; A and B both correct in 17 episodes. Outputs well-formed (17 malformed of 14,120); the model does not know these long-tail facts (birth years of minor people, final venues) |
| `lookup_server_{rtn,awq,noise}_128_001`, `add_directb_server_rtn_128_001` (+ margin analyses) | `composition_*_server_{rtn,awq,noise}_128` | 61b9ef2 | weight quantization, group 128 (2-bit collapses everything). 3-bit lookup: RTN composed .58 vs staged .85 (matched +.25); AWQ .65 vs .97 (+.23 to +.37); RTN-matched noise .57 vs .93 (+.15 to +.47). 4-bit: composed .87–.93, matched ≤ +.08. lookup_add RTN 3-bit: composed .28 vs staged .74 (+.32) |
| `add_directb_server_{awq,noise}_128_001` (+ margin analyses) | `composition_add_directb_server_{awq,noise}_128` | 61b9ef2 | 3-bit: AWQ composed .66 vs staged .90 (matched +.10 to +.15); matched noise .29 vs .91 (+.48 to +.59); 4-bit ≤ +.15; 2-bit collapse |
| `celebrities_qwen7b_discovery_001_dense` | `celebrities_qwen7b_discovery` | 351315e | Compositional Celebrities, discovery 3,333: A .64, B .60, composed .19, staged .44; both hops known 1,304, composed given both .40. Country-property categories usable (capital, TLD, currency, calling code: composed given both .60–.82); birth-year/date and foreign-name categories near 0 |
| `geography_qwen7b_discovery_001_dense` | `geography_qwen7b_discovery` | 1fc0662 | geography v1 (Wikidata snapshot `_005`, 7,102 episodes, 19 compositions), discovery 3,837: A .65, B .94, composed .70, oracle .93, staged .90; both hops known 2,304, composed given both .83. Weakest: "capital of the country where <city> is" (.50; answers the regional capital, e.g. Rajkot → Gandhinagar) |

| `lookup_llama31_8b_wanda_128_001` (+ margins `lookup_llama31_8b_token_audit_001_margins_128_001`, analysis `lookup_llama31_8b_margin_analysis_128_001`) | `composition_lookup_llama31_8b_wanda_128` | a7db512 | Llama-3.1-8B-Instruct `0e9e39f`. Dense A .82, B .98, composed .74, staged .84. Keep .5: composed .42–.52 vs staged .73–.75, A ≥ .96; matched +.16 to +.28, all 6 CIs above 0. Keep .4/.3 collapse (A ≤ .28) |
| `add_directb_llama31_8b_wanda_128_001` (+ margins, analysis) | `composition_add_directb_llama31_8b_wanda_128` | a7db512 | **format failure**: dense B .28, composed 0. Llama explains ("To find the answer, we need to add…") despite "Reply with one integer only"; 60% of B and all composed outputs malformed. Not usable; policy check on discovery queued (`queue_2026-12-12r.sh`) |
| `geography_v2_build_002` (snapshot `wikidata_geo_2026-12-11_008`) | builder v2 | 9987f4a | 4,771 episodes, 29 compositions, discovery 2,039 / validation 1,377 / test 1,355; largest component 173; popularity tertiles balanced. `_001` superseded after a manual sample check (echo and 2-char aliases, minor streams as city rivers, head named in bridge) |
| `{lookup,add_directb}_llama31_8b_policy_{chat,system}_discovery_001_dense` | `composition_*_llama31_8b_policy_*_discovery` | 9987f4a | Llama dense, discovery 64 groups. add: chat malformed B .69 / composed 1.0; system message (`tokenizer_chat_system_v1`) malformed 0, B .58, composed .53, staged .59 → system chosen for add. lookup: chat works (composed .62, staged .89); kept chat for comparability |
| `geography_v2_qwen7b_discovery_001_dense` | `geography_v2_qwen7b_discovery` | 8ee257b | 7B, discovery 2,039: A .84, B .92, composed .58, staged .83 |
| `geography_v2_qwen7b_wanda_001` | `geography_v2_qwen7b_wanda` | 8ee257b | closed-book, validation 1,377, composed calib, 3 seeds. Dense composed .60 / staged .77. Keep .5: .52–.53 vs .73; keep .4: .38–.39 vs .58–.60. Raw composed − staged damage +.02 to +.04, all CIs cover 0. **No composition-specific damage** (no margin run) |
| `celebrities_qwen7b_wanda_001` | `celebrities_qwen7b_wanda` | 8ee257b | closed-book, 5 country-property categories, validation 690, 3 seeds. Dense composed .63 / staged .70. Keep .5: raw +.01 to +.04 (CIs cover 0); **keep .4: composed .26–.27 vs staged .44–.47, raw +.12 to +.13, 3/3 CI > 0** (no margin run; dense composed below staged) |
| `add_directb_llama31_8b_system_wanda_128_001` (+ margins `_system_margins_128_001`, analysis `_system_margin_analysis_128_001`) | `composition_add_directb_llama31_8b_system_wanda_128` | 523d499 | Llama, system policy. Dense A 1.0, B .72, composed .65, staged .72. **Keep .7/.6: composed .34–.44 vs staged .67–.88, raw +.25 to +.41, matched +.42 to +.60, 12/12 CI > 0.** Keep .5: B collapses (≤ .12), composed 0 |
| `lookup_llama31_8b_wanda_curve_128_001` (+ analysis `lookup_llama31_8b_curve_margin_analysis_128_001`, chat margins) | `composition_lookup_llama31_8b_wanda_curve_128` | 523d499 | Llama dense curve, composed calib, 3 seeds. Matched composed − staged: keep .8 +.07 (2/3 CI cover 0); .7 +.15 to +.19; .6 +.33 to +.35 (composed .57–.58 vs staged .97–.98); .45 +.14 to +.25 (malformed .5+, collapse) |
| `{geography_v2,celebrities}_qwen7b_margins_001` | `*_qwen7b_wanda` (alias-set margins) | ef52207 | dense closed-set margins (same-template answers + intermediate): composed median 3.7/3.9 vs weaker link 10.3/5.9 (geography/Celebrities); composed inside chain range .999/.997 → matching identifiable |
| `{geography_v2,celebrities}_qwen7b_wanda_margin_analysis_001` | — | ef52207 | matched composed − staged: geography keep .5 +.04–.05 (CIs cover 0), **keep .4 +.07–.11 (3/3 CI > 0; adjusted log-odds CIs cover 0)**; Celebrities keep .5 +.02–.05 (cover 0), **keep .4 +.13–.14, adjusted +.82–1.0 (3/3 CI > 0)** |
| `{geography_v2,celebrities}_qwen7b_{rtn,awq,noise}_001` (+ `_margin_analysis_001`) | `*_qwen7b_{rtn,awq,noise}` | ef52207 | 4/3-bit, group 128. 4-bit ≈ 0 everywhere. 3-bit matched: **AWQ geography +.06–.12, Celebrities +.06–.11 (6/6 CI > 0)**; RTN geography +.02 (cover 0), Celebrities +.07 (borderline); matched noise geography +.02–.08 (1/3 CI > 0), Celebrities +.04–.06 (cover 0). Composed .40–.48 vs staged .53–.74 at 3 bits |
| `geography_v2_llama31_8b_policy_{text,textsystem}_discovery_001_dense` | `geography_v2_llama31_8b_policy_*_discovery` | c2844c3 | Llama dense, discovery 2,039: text A .89, B .94, composed .42, staged .87; text+system composed **.58** (others equal), malformed 0 both. Rule fixed in advance (higher composed) selects text+system |
| `geography_v2_llama31_8b_text_{wanda,awq}_001` (+ margins `geography_v2_llama31_8b_margins_001`, analyses) | `geography_v2_llama31_8b_text_*` | c2844c3 | **protocol deviation**: queue v picker read a wrong path and fell back to the text policy; kept as a secondary measurement, rerun with text+system in queue w. Dense composed .46 (median margin −.75), staged .88. Wanda matched: .7 +.07–.12, .6 +.15–.18, .5 +.15–.20 (8/9 CI > 0). AWQ 3-bit matched −.08 to −.13 (A drops .96→.81), 4-bit ≈ 0 |
| `{lookup,add_directb}_llama31_8b_localization_r0{6,7}_composed{11,23}_001` | Llama curve / system configs, window 1 | c2844c3 | logit lens: dense composed final overtakes intermediate late (lookup L24, add L20); after pruning B/oracle reach the same final-layer win rate as dense, composed loses it in the last layers (lookup L32 .73→.57–.59, add .97→.80). Restoring any single layer recovers at most .27–.32 of the gap (lookup L3, L7; L4 harms), add ≤ .09; last layers 28–31 ≈ 0 |
| `geography_v2_llama31_8b_textsystem_{wanda,awq}_001` (+ margins `geography_v2_llama31_8b_textsystem_margins_001`, analyses) | `geography_v2_llama31_8b_textsystem_*` | c2844c3 | **protocol policy** (queue w). Dense A .95, B .91, composed .61 (median margin 1.6), staged .88. Wanda keep .7/.6/.5: composed .55–.57/.52–.53/.37–.39 vs staged .84–.85/.79–.80/.68–.70; **matched −.02 to +.06, all 9 CIs cover 0**. AWQ 4-bit matched −.04 to −.06, 3-bit −.07 to +.02 (A drops .95 → .81). **No composition-specific damage** |
| `{lookup_llama31_8b,lookup_qwen7b,add_directb_llama31_8b}_backpatch_r0{6,4,7}_composed11_001` | Llama curve / Qwen harsh / Llama system configs | e520119 | back-patching (last-position output of layer s written into layer t, gaps 2–8, stride 2; other-episode control at gap 4), validation, pairs swept on this split. **Llama lookup keep .6**: best pruned 6→14 composed .59 → .70 (fixes .28 of failures), dense best .73 → .82 (fixes .32): helps dense and pruned alike. **Qwen lookup keep .4**: pruned 14→20 .74 → .86 (fixes .52), dense at ceiling (.96). **Llama lookup_add keep .7**: 10→16 pruned composed .38 → .95 (fixes .95), B .84 → .86, oracle .79 → .99; dense .66 → .95, B .73 → .88. Other-episode control at gap 4 is lower only on average over all targets; at the selected pairs it is about as good (see frozen runs). Mean over targets at gap 4 ≈ unpatched (only some pairs help). Bug: column `fixed/pruning-induced` counted all dense-correct cases; fixed in the script (per-episode `episodes.csv`) |
| `*_backpatch_frozen_r0{6,4,7}_{validation_s23,validation_s37,discovery_s11}_001` (queue y; dir names for s37/discovery got prefixed by the previous run name: `run()` overwrote `$tag`) | frozen pairs from queue x | fe1a22e | **Repair replicates** on new masks and on discovery: lookup_add 10→16 pruned composed .41–.45 → .95–.96 (fixes 93–100% of pruning-induced failures), dense .54–.66 → .87–.95; Qwen lookup 14→20 .75–.80 → .86–.88 (fixes .42–.53); Llama lookup .56–.65 → .68–.73 (fixes .41–.54). **But the other-episode control works almost as well** (lookup_add .90–.93, Qwen .88–.91, Llama lookup equal): the repair is not episode-specific, so it does not show that the episode's own second hop runs out of depth |
| `{add_directb_llama31_8b,lookup_qwen7b,lookup_llama31_8b}_backpatch_controls_r0{7,4,6}_{validation_s23,discovery_s11}_001` | frozen pairs, `--foreign-config` | 07fc24c | controls at the frozen pair, pruned composed (validation s23 / discovery s11). **lookup_add Llama 10→16**: none .41/.41, own .96/.95, **mean state .96/.95**, same-layer other episode .41/.38 (no help), B-prompt state .85/.74, lookup-task mean .15/.12 (hurts). **Qwen lookup 14→20**: none .75/.80, own .88/.88, mean .88/.85, same-layer .76/.80, B-prompt .94/.95, add-task mean .92/.85. **Llama lookup 4→12**: none .56/.65, own .70/.73, mean .67/.73, same-layer .57/.64, B-prompt .71/.75, add-task mean **.85/.87** (dense .73 → .96). B stays ≥ .98 on lookup. Mean vectors are computed on the evaluated prompts (move to discovery before any claim) |
| `{add_directb_llama31_8b,lookup_qwen7b,lookup_llama31_8b}_backpatch_heldout_r0{7,4,6}_validation_s{23,37}_001` | frozen pairs, `--vector-config`/`--foreign-vector-config` (discovery) | bf11b8a | **held-out vectors** (means estimated on discovery prompts in the same model state, applied on validation, new masks): pruned composed, s23/s37: lookup_add none .41/.45 → **same-task vector .97/.95** (fixes 100% of pruning-induced), other-task .14/.15; Qwen lookup .75/.77 → same-task .88/.88, **add-task .91/.92**; Llama lookup .56/.59 → same-task .67/.67, **add-task .85/.83** (dense .73 → .96). B unchanged (≤ ±.04 except lookup_add other-task). Held-out ≈ in-sample means: no leakage effect |
| `{add_directb_llama31_8b,lookup_qwen7b,lookup_llama31_8b}_backpatch_awq3_validation_s{23,37}_001` | `composition_*_awq3_128`, frozen pruning pairs, discovery vectors | 06322ed | AWQ 3-bit, compressed composed s23/s37. **Llama lookup_add**: whole-model collapse (B .19–.20, composed .05–.06); no patch helps (≤ .10). **Llama lookup**: .24/.42 → held-out same-task vector .59/.66, **add-task vector .77/.73** (fixes 63–82% of compression-induced failures); B also recovers .78–.82 → .92–.95. **Qwen lookup**: .66/.70 → same-task vector .66/.73 (weak), add-task .66/.69, but **same-episode B-prompt state .90/.93**. Same-layer control null everywhere. Pairs not reselected for AWQ |
| `{add_directb,lookup}_llama31_8b_backpatch_awq4_validation_s{23,37}_001` | `composition_*_llama31_8b*_awq4_128`, frozen pruning pairs, discovery vectors | 04bdfa4 (controls from cf25eee in all but add s23: script updated before that run started) | AWQ 4-bit Llama. **lookup_add**: composed .52/.38 vs dense .66 with B intact (.77/.85): composition-specific damage at 4 bits; held-out same-task vector .74/.58 (fixes 51–60%), own .84/.67; other-task vector no help. **lookup**: mild (.66/.62 vs .73); add-task vector .89/.86 (above dense). Norm-matched random and dimension-shuffled mean vectors *destroy* B/oracle (e.g. B .00–.30); same-layer mean null |
| `{add_directb_llama31_8b,lookup_qwen7b,lookup_llama31_8b}_backpatch_randctl_r0{7,4,6}_validation_s{23,37}_001` | frozen pairs, discovery vectors | cf25eee | **norm-matched controls (Wanda)**, pruned composed s23/s37: lookup_add held-out vector .97/.95 vs same-layer mean .40/.45 (= none .41/.45), random norm-matched .00/.00 (B .62–.66), shuffled-dims mean .28/.20 (B .00). Qwen lookup .88/.88 vs same-layer mean .76/.77 (none .75/.77), random .30/.24 and shuffled .00 (B .00). Llama lookup .67/.67 vs same-layer mean .56/.58 (none .56/.59), random .00, shuffled .55/.59 (oracle .00). Replacing the state with any vector of that norm but without the later layer's content breaks the model; the same layer's own mean is harmless but repairs nothing |
Superseded: `lookup_server_margin_analysis[_harsh]_128_001` used the ridge-adjusted model
(|log-odds| 5–8 under quasi-separation, e.g. −5.4 where raw was 0); use the `_firth_` runs.

## Confirmation on test (pre-registered, 2026-12-18)

Protocol `docs/projects/icml2027_test_protocol.md`, frozen at 39056f8; analysis `results/confirm_analysis_test_001/`.
Primary family (Holm, one-sided, alpha .05; 3 mask seeds pooled, 128 test groups): **8/8 confirmed** (Holm p .0008 each).

| Claim | Test estimate [one-sided 95% lower bound] | Validation |
|---|---|---|
| H Qwen lookup, Wanda .4 | +.18 [+.12] | +.21 |
| H Qwen lookup_add, Wanda .4 | +.43 [+.34] | +.38 |
| H Llama lookup, Wanda .6 | +.25 [+.16] | +.34 |
| H Llama lookup_add, Wanda .7 | +.33 [+.20] | +.54 |
| H Qwen lookup, AWQ 3-bit | +.26 [+.19] | +.30 |
| R Llama lookup_add 10<-16, held-out vs same-layer mean | +.50 [+.43] | +.57 |
| R Qwen lookup 14<-20 | +.09 [+.05] | +.12 |
| R Llama lookup 4<-12 | +.09 [+.06] | +.11 |

Test accuracies, dense -> compressed (mean of 3 seeds), A/B/composed/staged:
- Qwen lookup Wanda .4: .98/1.0/.95/.99 -> 1.0/.99/.77/.99. AWQ3: -> .95/.99/.66/.97.
- Qwen lookup_add Wanda .4: 1.0/.97/.97/.97 -> 1.0/.66/.20/.66. AWQ3: -> .97/.82/.67/.81.
- Llama lookup Wanda .6: .84/.99/.77/.90 -> .97/.99/.62/.96.
- Llama lookup_add Wanda .7: 1.0/.69/.59/.70 -> 1.0/.81/.47/.80.

Secondary (unadjusted):
- Qwen lookup_add AWQ3 +.11 (p .023).
- **Closed-book did not replicate**: geography -.03 (p .84), Celebrities +.03 (p .21). Validation had +.07-.14.
  Compression hurts everything there (A and staged fall too), with no composition-specific excess.
- Foreign-task vector: Llama lookup +.28, Qwen lookup +.12, Llama lookup_add -.37 (harmful, as on validation).
- Same-episode B-prompt state beats same-layer mean in all three (+.13 to +.31).
- Held-out vector beats norm-matched random in all three (+.69 to +.96) and the shuffled-dims mean in two;
  Llama lookup vs shuffled +.04 (p .11).

## MuSiQue 2-hop, real text (queue 2026-12-18a; discovery -> validation, test untouched)

- Data: `import_musique.py` on official `musique_ans_v1.0_dev.jsonl` (sha256 15fa6379..., two mirrors identical),
  `results/musique_2hop_import_002` (records sha256 fe1de169...): 1216 episodes (discovery 486 / validation 365 /
  test 365; 487 components). Same passages (2 supporting + 2 distractors) in every variant; A/B from the
  official decomposition; 38% of steps were `subject >> relation` and use our template.
- Choices fixed before any MuSiQue result (carried over from the controlled tasks): policy
  `tokenizer_chat_text_system_v1` for both models (`tokenizer_chat_text_v1` checked on discovery only);
  back-patching at Qwen keep .4 / Llama keep .6; pair picked on discovery by `pick_backpatch_pair.py`;
  back-patching on 64 discovery / 96 validation groups (runtime).
- Queue: `results/logs/queue_2026-12-18a.sh`.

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

6. **lookup_add shows the largest composition-specific loss.** Arithmetic itself is
   pruning-sensitive (B .49–.74 at keep .4), yet composed falls far below the staged chain
   (.16–.27 vs .52–.74); margins overlap well (.984) and the Firth model is not sparse here.
7. **Difficulty widens the dense gap and the pruning gap.** Dense composed: v1 .96, filler24
   .79, items8 .69, items16 .27, while A/B/staged stay ≥ .95. With identical masks, extra
   composed damage beyond margin grows from +.12–.22 (v1, keep .4) to +.19–.45 (filler24,
   items8). items16 is at floor (dense composed .27), so its contrast is uninformative.
8. **Damage is distributed, decision is late.** No single restored layer repairs composed;
   layers 11 and 18 help in both conditions, 16–17 hurt (restoration is not additive). In the
   dense model the final answer overtakes the intermediate only at layers 22–24; pruning
   leaves ~20% of composed and ~80% of oracle prompts stuck on the intermediate there.
   First-token lens, two conditions, descriptive only.

9. **Scaling.** The composed-specific loss is not a 7B quirk: Qwen2.5-3B shows it on lookup
   at keep .5 (+.44–.52 beyond margin), where its constituents are still ≥ .85. Smaller models
   are weaker at composing even dense (1.5B lookup .53; add .13–.23) and collapse earlier, so
   their contrasts are at floor. The sparsity at which the gap opens differs by size.

10. **Small component protection does not mitigate.** 16 discovery-selected heads/MLP groups
    (Q/O rows only) leave composed at the plain-Wanda level in both families. Consistent with
    distributed damage (observation 8). Next candidate: layer-band sparsity reallocation.

11. **Layer-band reallocation hurts.** Keeping any 4-layer band at .7 forces .65 elsewhere;
    composed falls below uniform for every band (.32–.72 vs .76), most when the first or last
    band is spared, while A/B/staged stay high. Composed damage is convex in per-layer
    sparsity; no band-level mitigation at this budget.
12. **SparseGPT shows no composition-specific damage at keep .5/.4 (lookup).** Composed stays
    at the dense level. Either Wanda's mask without weight updates causes the effect, or
    SparseGPT is simply milder at the same sparsity. Needed: harsher SparseGPT budgets
    (keep .3/.2) compared at matched atomic damage, and the lookup_add result (running).
13. **SparseGPT delays, but does not remove, the lookup effect.** On lookup the extra composed
    damage appears only at keep .2 (composed .66–.73 vs staged ≥ .98; matched up to +.39),
    so it is not Wanda-specific; SparseGPT needs a harsher budget to reach it. On lookup_add
    SparseGPT damages B (addition) first and composed tracks staged at every budget, unlike
    Wanda. Layer bands also fail on lookup_add (observation 11 holds).
14. **SOCRATES is out of reach for 7B.** Dense knowledge of both hops is ~0.6% on discovery,
    so the closed-book track cannot run on Qwen2.5-7B as imported; it needs a much larger model
    (PLGrid) or a source of more popular facts.
15. **Quantization reproduces the composition-specific damage.** At 3 bits composed falls far
    below staged beyond the margin control (lookup RTN/AWQ, lookup_add RTN), while A/B stay
    high; 4 bits is nearly harmless and 2 bits destroys everything. Noise matched to the RTN
    error per block does the same, so the effect follows the size of the weight perturbation,
    not quantization structure. With Wanda and SparseGPT (keep .2), this gives three
    compression families showing extra composed damage (observations 12–13).
16. **Closed-book tracks are feasible at 7B, unlike SOCRATES.** Geography (built from a
    Wikidata snapshot) and the country-property part of Compositional Celebrities have
    enough episodes with both hops known for a pruning/quantization screen on validation.
    Geography caveat: cities are dominated by a few countries (largest component 1,088
    episodes), so validation is smaller than planned (1,582); a per-country city cap in v2
    would balance it.
17. **The lookup effect replicates in a second model family.** Llama-3.1-8B-Instruct at keep .5
    shows the same composed-beyond-staged damage after margin matching (+.16 to +.28) while A
    stays intact. Llama is more fragile: keep .4 already collapses all variants.

18. **Llama shows a dose-response curve on both context-supplied families.** Lookup: no effect
    at keep .8, then +.15–.19 (.7) and +.33–.35 (.6) beyond margin; lookup_add (system prompt):
    +.42–.60 at .7/.6 before B collapses at .5. Staged stays at or above dense.
19. **Closed-book composition is mostly robust to Wanda (7B).** Geography v2: composed and staged
    lose about the same (+.02–.04, CIs cover 0) at keep .5/.4. Celebrities country properties:
    no effect at .5, +.12–.13 at .4 (raw; no margin control yet). The effect may be specific to
    composing over context-supplied facts; a margin analysis on the closed-book runs is pending.

20. **With margin matching, closed-book composition shows a smaller but real effect.** At keep .4
    (Wanda) and AWQ 3-bit, composed loses more than the staged chain beyond dense margin in both
    closed-book sets (+.06 to +.14, CIs above 0); none at keep .5 or 4 bits. Context-supplied
    tasks show +.15 to +.60 at milder compression, so the effect is 3–5x weaker for parametric
    facts. Revises observation 19 (raw contrasts understated it).

21. **Llama localization matches Qwen: distributed damage, late failure of the composed readout.**
    No single layer repairs composed; the pruned model still forms the final answer mid-network
    for composed prompts but loses it in the last layers, while B and oracle do not.

22. **Closed-book on Llama: no effect under the protocol policy.** With the system message
    (selected on discovery) matched extra damage is ≈ 0 at keep .7–.5 and AWQ 3/4-bit. The text
    policy (weaker dense composed .46) showed +.07–.20, so the closed-book result depends on the
    prompt format and dense difficulty. Closed-book is a boundary condition, not the main claim.
23. **Error types differ by family.** Lookup: 85–97% of composed errors output the intermediate
    (both models, dense and pruned up to keep .6/.4): the second hop is not taken. lookup_add
    (Llama): errors are other numbers, almost never the intermediate (≤ 1%) until B collapses.

24. **A later-layer "stage" state at the answer position repairs pruned composition.** At the
    frozen pairs (replicated on new masks and on discovery): a single mean later-layer state
    repairs as well as the episode's own state (lookup_add .41 → .95–.96); the same-layer state
    of another episode does nothing, so the *later* layer is what matters, not perturbation.
    The useful signal is content-free but task-dependent: for lookup_add a lookup-task state
    hurts (.15); for lookup an addition-task state helps more than the own state (Llama .56 →
    .85, dense .73 → .96), consistent with lookup errors being "stopping at the intermediate"
    and the addition state signalling "one more operation". Vectors estimated on discovery
    transfer to validation unchanged (lookup_add .41 → .96; lookup with the addition vector
    .56 → .85 Llama, .75 → .91 Qwen). Ready to freeze for test.

25. **The stage-vector repair transfers to quantization only partly.** AWQ 3-bit: on Llama lookup
    the discovery vectors repair most compression-induced failures (add-task vector .24–.42 →
    .73–.77), but B is also damaged there; on Qwen lookup a shared vector barely helps at the
    pruning-selected pair while the episode's own single-hop (B) state repairs .66–.70 → .90–.93,
    so quantization also removes episode-specific information. Llama lookup_add collapses.
    Claim the shared-vector repair for pruning; report quantization as partial.

26. **Norm-matched controls confirm content specificity of the repair.** A random direction or the
    dimension-shuffled mean at the same norm destroys B/oracle; the same-layer mean leaves the
    model as pruned. Only the later layer's (held-out) mean repairs. AWQ 4-bit on Llama
    lookup_add shows composition-specific damage (composed .38–.52 vs .66, B intact) that the
    held-out vector repairs by 51–60%.

## Open follow-ups

- **Running (queues g, h, 2026-12-10, `results/logs/queue_2026-12-10{g,h}.sh`):** per family
  (lookup v1, then lookup_add direct_b), 7B validation, 128 groups, composed calibration:
  (1) *layer-band sweep* at model keep .4: uniform plus every 4-layer band (start 0, 4, ..., 24)
  kept at .7 while the other layers share the rest (same size-weighted model budget), seeds
  11/23/37. All positions are swept, so this is a validation *selection* step; a chosen band
  would be claimed only on test. (2) *SparseGPT grid* keep .5/.4, composed + mixed, seeds
  11/23/37 (block 128, damping .01, escalated x10 on failed factorization and reported).
  Margin analysis with the earlier Wanda bin edges after each. Then (queue h) SOCRATES dense
  competence on discovery (`socrates_qwen7b_discovery`, fill-in-the-blank chat policy).
  Queue k (2026-12-11, `queue_2026-12-11k.sh`, lookup done): quantization screens (screen `quantizer`): RTN,
  AWQ-style and RTN-matched noise at 4/3/2 bits, group 128, composed calibration (AWQ/noise seeds
  11/23/37), both families + margins. AWQ smoke: 107 s, peak 16.6 GiB, output error .75x RTN.
  Queue j (after h): SparseGPT keep .3/.2 (composed + mixed, 3 seeds), both families + margins.
  SparseGPT GPU smoke (2 groups): ~5 min pruning per condition, peak 20 GiB; 1 of 196
  projections needed damping .1.
- **Done (queue o, 2026-12-11):** Llama-3.1-8B-Instruct (rev `0e9e39f`): token audit, dense
  margins, Wanda keep .5/.4/.3 (composed + mixed, 3 seeds), margin analysis; both families.
- **Planned for the paper (agreed 2026-12-08; in order of value):**
  1. *Mitigation*: component protection failed (observation 10); layer bands running (above).
  2. *Second model family*: Llama-3.1-8B-Instruct (Llama adapters exist; gated on HF: needs
     the user's accepted license + token on the server, never in configs). Same configs.
  3. *Second compression method*: SparseGPT implemented and running (`sparsegpt.py`; screen
     `pruner`). Quantization (RTN/AWQ in `weight_compression.py`) still needs a screen adapter.
  4. *SOCRATES closed-book track*: imported; 7B knows almost none of the facts (obs. 14).
- Mitigation: protect layers 11/18 (or components selected on discovery) vs random and
  layer-cost-matched protection at the same budget (`docs/protected_pruning.md`).
- Localization with multi-layer windows (e.g. 20–24) and component-level probes on discovery.
- Scaling within Qwen2.5 (1.5B, 3B here; 14B+ needs more GPU memory; PLGrid being explored).
