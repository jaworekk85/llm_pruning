# Code map

Read the named module for a task; avoid opening datasets/results wholesale.

## Shared core (`src/llm_pruning/`)

| Module | Purpose / entrypoints |
|---|---|
| `models.py` | HF model/tokenizer loading, device/dtype resolution; `load_model` supports revision and local-only loading. |
| `prompts.py` | Legacy domain text-file prompt loading. |
| `prompt_records.py` | QA metadata schema, JSONL loading/validation and domain filtering/grouping. |
| `choice_records.py` | MC metadata schema, JSONL loading/validation, domain/subject filtering, normalized input identity. |
| `targets.py` | `TargetSpec`, generic field grouping and dataset-wide `validate_split_isolation`. |
| `baseline_config.py` | Strict `BaselineConfig` JSON loading; config-relative paths and explicit target/evaluation settings. |
| `run_artifacts.py` | `RunArtifacts` lifecycle and overwrite protection, dataset fingerprints, commit/environment metadata. |
| `mc_prompts.py` | Explicit legacy/plain/native-tokenizer chat MC policies, aligned letter/choice-text instructions and template fingerprints. |
| `mc_evaluation.py` | Shared batched candidate likelihood scoring, `CandidateScore`/`RecordDecision`, decision construction. |
| `hooks.py` | Activation hooks/records for layers, MLP modules/neuron proxies and attention-head proxies. |
| `metrics.py` | Descriptive selectivity, effect size, concentration and decodability summaries. |
| `ablations.py` | Legacy component reference parsing and hook-based `AblationManager`. |
| `components.py` | `ComponentId` and model-bound `ComponentRegistry`: stable query-head/MLP-group IDs, validated Llama/Qwen2 projection/channel mapping, JSON-ready inventory. |
| `component_masks.py` | `ComponentMask`: reversible zeroing before attention output/MLP down projections; GQA-aware, validated selections and exception-safe cleanup. See `docs/component_masks.md`. |
| `component_activations.py` | Target-aware `ComponentActivationCollector` with stable IDs and explicit prompt/answer masks; compact statistics at mask sites, checked tokenization boundaries. |
| `record_selection.py` | Shared MC dataset preflight, split isolation and seeded per-target-value sampling for baseline/activation runners. |
| `token_regions.py` | Shared exact-prefix prompt/answer tokenization, padding masks and position IDs; chat special-token ownership. |
| `discovery_selection.py` | Completed discovery-run provenance/coverage checks and generic per-target activation selectivity rankings. |
| `causal_evaluation.py` | Seeded disjoint random/layer/cost-matched masks, same-example MC evaluation, paired per-target damage and control contrasts. |
| `mask_uncertainty.py` | Paired crossed bootstrap, finite-mask-pool correction, multiplicity and validation-only mask precision planning. See `docs/mask_uncertainty.md`. |
| `wanda.py` | `SequentialPruning` base (calibration capture, block propagation, CPU restoration; per-layer sparsity lists, `band_sparsities` at a fixed model budget) and reversible row-wise Wanda; explicit `decoder_stack` adapters (Llama/Qwen2 `model.layers`; Qwen2-VL/2.5-VL language decoder with image calibration; Qwen2-VL vision blocks via `part="vision"`, packed tokens), padding-aware norms, actual dense storage/nonzero counts; optional `ProtectedLines` protection with per-matrix matched budgets. |
| `sparsegpt.py` | Sequential unstructured SparseGPT (OBS updates, damped Hessian with escalation) on the same adapters/loop as Wanda (`SequentialPruning`). |
| `alias_answers.py` | Free-text answers vs alias sets (`alias_match_v1`: normalization, first line, whole-word match) and answer extraction for staging. |
| `protected_pruning.py` | Component IDs → protected weight rows/columns (GQA-aware), footprints, unprotected/selected/random/layer-cost-matched protection conditions and the task-agnostic `run_protection_conditions` loop. See `docs/protected_pruning.md`. |
| `answer_probes.py` | Teacher-forced gold-answer NLL, single-component short-answer causal probes, cluster-weighted target-vs-reference rankings and top-k selection. See `docs/protected_pruning.md`. |
| `compression_frontier.py` | Prompt-only discovery calibration and held-out per-value/non-target/explicit-core quality at fixed independent pruning budgets. |
| `organization_diagnostics.py` | Discovery-only activation/causal vectors, concentration, overlap and repeated-run stability with coverage and signed-score preservation. |
| `layer_readout.py` | Logit lens: per-layer log-probs of caller-chosen candidate tokens at the answer position via the model's own final norm/unembedding (Llama/Qwen2/Mistral adapters). |
| `answer_margins.py`, `margin_analysis.py` | Closed-set teacher-forced answer margins (gold vs best alternative); margin-matched and margin-adjusted (Firth logistic, sparse-event flag) damage contrasts with cluster bootstrap. See `docs/composition_validation_plan.md`. |
| `layer_patching.py` | Last-position layer outputs; back-patching a later layer's state into an earlier layer (prompt pass only); arbitrary per-prompt vector patches. |
| `confirmation.py` | Pooled (across strata) one-sided cluster bootstrap and Holm correction for confirmatory claim families. |
| `scenes.py` | Deterministic synthetic coloured-shape scenes: JSON specs, non-overlapping layouts, fingerprints, PIL rendering (`shapes_v1`). |
| `weight_compression.py` | Calibration-free reversible compression on the same projection adapters: per-row magnitude pruning and simulated RTN weight quantization (asymmetric, per input group). |
| `signal_detection.py` | Yes/no sensitivity d' and criterion c (log-linear correction) from counts or 0/1 correctness. |
| `vision_language.py` | Image+text→text models: loading, chat-formatted single-image prompts, greedy short answers, teacher-forced answer log-probs and closed-set margins. |
| `token_audit.py` | Tokenizer-only audit of short-answer prompts: exact formatted lengths per group, context fit with reserved generation tokens, answer-boundary merges and multi-character answer tokens. |
| `short_answers.py` | Strict integer parsing, integer and fill-in-the-blank plain/native prompt policies, greedy generation with left-padding/context guards. |
| `linked_tasks.py` | Linked QA metadata on `PromptRecord` (integer or alias-set answers), full source/fact/episode split audit, staged inputs and decisions. |
| `composition_analysis.py` | Full-cohort A/B/composed/oracle/staged readouts and paired source-group bootstrap; descriptive control contrasts. |

## Experiment entrypoints (`experiments/`)

| Script(s) | Purpose |
|---|---|
| `icml2027/run_target_baseline.py` | Config-driven baseline per target-field value; `--validate-only` performs config/data preflight. |
| `icml2027/build_composition_data.py`, `composition_data.py` | Deterministic context-supplied data or numeric-fact import; split source groups before variants; fresh manifests. |
| `icml2027/build_controlled_composition.py`, `controlled_composition.py` | Research feasibility candidate: shared-evidence lookup→lookup / lookup→addition, executable labels, complete paired probes, expansion preserving splits; difficulty knobs `items` (confusable entities) and `filler` (lure-free irrelevant facts); wording `question_style`. See `docs/composition_benchmark_design.md`. |
| `icml2027/composition_controls.py` | Reference-only primary estimates and separate behavioral sensitivity/invariance probe readouts. |
| `icml2027/run_composition_localization.py` | One pruned condition: dense vs pruned logit lens (final vs intermediate) and a per-layer restoration sweep (`WandaPruning.dense_layers`). Exploratory, not on test. |
| `icml2027/run_composition_backpatch.py` | Back-patching sweep or frozen pairs with mechanism controls and discovery (held-out) vectors; test split only via a frozen `--backpatch-protocol`. |
| `icml2027/analyze_composition_confirmation.py`, `freeze_test_protocol.sh`, `run_test_protocol.sh` | Confirmation plan (primary Holm family + secondary) over test runs; freeze and run scripts. See `docs/projects/icml2027_test_protocol.md`. |
| `icml2027/analyze_composition_errors.py` | Exploratory feature/fragility analysis of composed failures after pruning (CPU): generator features, dense margins, Firth model, per-episode fragility. |
| `icml2027/compute_composition_margins.py`, `analyze_composition_margins.py` | Dense answer margins for the screen cohort (GPU) and the margin-controlled composed-vs-staged analysis of a finished screen (CPU). |
| `icml2027/probe_composition_components.py` | Discovery-only component answer-loss probes on linked tasks; ranking and `selection.json` for protected pruning; `--validate-only`. |
| `icml2027/run_protected_composition_screen.py` | Validation screen of plain vs selected vs matched random protection at each Wanda budget; selection provenance checks; `--validate-only`. |
| `icml2027/audit_composition_tokens.py` | Tokenizer/config-only audit of a composition dataset for a pinned model (static + gold-staged prompts, calibration token pools); `--model-name/--revision/--dataset-path` overrides. |
| `icml2027/plan_composition_precision.py` | Offline independent-source-group size scenarios, known-range bounds and assumed-SD power approximations; no inference. See `docs/composition_validation_plan.md`. |
| `icml2027/import_socrates.py` | SOCRATES CSV → linked alias-set episodes; component-grouped, type-stratified splits; ambiguity exclusions; audit. See `docs/factual_composition_design.md` §9. |
| `icml2027/import_musique.py`, `pick_backpatch_pair.py` | MuSiQue-Answerable 2-hop → linked context-supplied alias-set episodes (shared passages for all variants; decomposition steps as A/B); discovery-only layer-pair picker for back-patching. |
| `icml2027/run_composition_screen.py`, `composition_config.py` | Generation screen with `pruner` (Wanda/SparseGPT), optional `layer_bands` reallocation, or `quantizer` (RTN/AWQ/matched noise at `bits`), exact calibration token budgets, staged evaluation, artifacts and frozen test lock; no-model preflight. See `docs/projects/icml2027.md`. |
| `iccv2027/binding_scenes.py`, `build_binding_scenes.py`, `run_binding_baseline.py`, `run_binding_screen.py`, `analyse_binding_sdt.py` | Attribute-binding benchmark (constituent/binding/isolated-control probes), dense VLM competence check with margins, and the compression screen (Wanda/magnitude/RTN on language or vision part; validation constituent-vs-binding damage with margin control). Layouts: distinct (v1, v2), shared features (v3); post-hoc d'/criterion reanalysis of a screen. See `docs/projects/iccv2027.md`. |
| `collect_component_activations.py` | MC target-aware head/MLP-group collection; shared baseline config + collection flags; exclusive artifacts and `--validate-only`. See `docs/component_activations.md`. |
| `evaluate_component_masks.py` | Held-out MC mask runner from a discovery run; provenance preflight, controls, paired outputs and exclusive artifacts. See `docs/component_causal_evaluation.md`. |
| `analyze_mask_uncertainty.py` | Analyze saved paired deltas without inference; fresh artifacts, intervals and pilot precision estimates. |
| `run_compression_frontier.py` | Independent target-calibrated Wanda, held-out `frontier.csv`, paired examples and dense-memory/sparsity separation; `--validate-only`. |
| `probe_component_importance.py` | Discovery-only singleton head/MLP-group causal probes; explicit subsets supported; `--validate-only`. |
| `analyze_component_organization.py` | Offline activation/probe concentration and overlap, plus stability across matching discovery runs. See `docs/pruning_and_organization.md`. |
| `generate_text.py` | Generation sanity check; top-level `main.py` is a legacy entrypoint. |
| `collect_activations.py` | QA/prompt activation collection; top-level `activations.py` is a legacy entrypoint. |
| `collect_choice_activations.py`, `collect_choice_answer_activations.py` | MC prompt/teacher-forced answer activation collection. |
| `analyze_activations.py`, `compare_component_rankings.py`, `plot_neuron_heatmap.py` | Activation scores, ranking comparisons and visualization. Legacy methods: `docs/legacy_activation_methods.md`. |
| `ablate_components.py`, `run_ablation_grid.py` | QA loss interventions, controls and budget sweeps. |
| `evaluate_mc_ablation.py` | Legacy domain-based MC ablations; shares scoring with the new baseline runner. |
| `bootstrap_mc_results.py`, `summarize_mc_curve.py`, `summarize_ablation_budgets.py` | Existing uncertainty and curve/budget summaries. |
| `import_mmlu_mc.py`, `import_sciq_mc.py`, `build_qa_v1.py` | Benchmark imports and deterministic QA seed builder. |
| `validate_prompts.py`, `validate_choice_prompts.py` | Existing metadata validation entrypoints. |

`tests/` contains cheap core/offline pipeline checks. `configs/experiments/icml2027/` and `configs/experiments/iccv2027/` contain runner configurations. `docs/projects/icml2027.md` describes its limits and next steps.
