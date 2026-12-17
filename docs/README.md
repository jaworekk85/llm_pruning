# Documentation index

Read `AGENTS.md` and `STATUS.md` first. Open only the owner of the current question.
A routine fix does not need the research strategy, long spec or literature audit.

## Current owners

| Question | Owning file |
|---|---|
| What can we study now and later? (Polish guide) | [Research capabilities](research_capabilities.md) |
| Current state and next action | [STATUS](../STATUS.md) |
| New GPU server: setup and ordered commands | [Server handoff](server_handoff.md) |
| PLGrid (Athena/Helios): Qwen 14B/32B setup, SLURM jobs, GPU-hour estimate | [PLGrid handoff](plgrid_handoff.md) |
| Research priorities, phases and partner scope | [Research strategy](research_strategy.md) |
| ICML runner contract, artifacts and lock | [ICML project](projects/icml2027.md) |
| ICML server runs: configs, code, results, observations | [ICML run log](projects/icml2027_results.md) |
| ICML 2027 confirmation (test split) protocol, 7–8B | [Test protocol](projects/icml2027_test_protocol.md) |
| Task semantics, probes and scientific acceptance | [Benchmark design](composition_benchmark_design.md) |
| Component-protected pruning contract | [Protected pruning](protected_pruning.md) |
| Closed-book factual composition track (SOCRATES/MuSiQue) | [Factual composition design](factual_composition_design.md) |
| Uncertainty, size and confirmation planning | [Validation plan](composition_validation_plan.md) |
| Current candidate's novelty and source log | [Related work for the paper (2026-12-17)](composition_related_work_2026-12-17.md); earlier [composition review](composition_novelty_review_2026-10-13.md) |
| Earlier prediction hypothesis and literature | [Main audit](../ICML2027_RELATED_WORK_AND_NOVELTY_AUDIT.md), §18–21 |
| ICCV side application: binding under compression (secondary) | [ICCV project](projects/iccv2027.md), [binding review](binding_novelty_review_2026-12-04.md) |
| Find relevant code | [Code map](code_map.md) |
| Prompt records, splits and dataset provenance | [Prompt dataset protocol](prompt_dataset_protocol.md) |

## Shared lab tools (independent of the current question)

| Tool | Owning file |
|---|---|
| Component IDs and reversible masks | [Component masks](component_masks.md) |
| Activation collection (heads, MLP groups) | [Component activations](component_activations.md) |
| Held-out causal mask evaluation, prompt policies | [Causal evaluation](component_causal_evaluation.md) |
| Mask budgets, bootstrap and precision planning | [Mask uncertainty](mask_uncertainty.md) |
| Wanda frontiers and organization diagnostics | [Pruning and organization](pruning_and_organization.md) |
| Legacy activation metrics, QA ablation, MC protocol | [Legacy methods](legacy_activation_methods.md) |
| General methodology beyond this pilot | [Research spec](../LLM_PRUNING_AGENT_RESEARCH_SPEC.md), selected sections |

Keep instructions in their owner; elsewhere link to them. STATUS reports milestones,
not the complete feature inventory. CLI implementations remain authoritative for
accepted flags/config fields. Preserve code/API paths and reproducibility artifacts.

## Historical versions

Superseded text is preserved **in full, byte for byte**, in commit
`58e27a0c126cd31458c6ef73e6dc369e67535a4a` (2026-10 cleanup) or `adc6906` (2026-11-29
merge; stub pointer files removed). No history rewrite or result deletion was performed.

| Material | Preserved version |
|---|---|
| Earlier README / legacy commands | [README](https://github.com/jaworekk85/llm_pruning/blob/58e27a0c126cd31458c6ef73e6dc369e67535a4a/README.md) |
| Full previous status / feature inventory | [STATUS](https://github.com/jaworekk85/llm_pruning/blob/58e27a0c126cd31458c6ef73e6dc369e67535a4a/STATUS.md) |
| Mixed composition/MC protocol and exercise details | [ICML project](https://github.com/jaworekk85/llm_pruning/blob/58e27a0c126cd31458c6ef73e6dc369e67535a4a/docs/projects/icml2027.md) |
| Station-count task review and earlier precision document | [Validation plan](https://github.com/jaworekk85/llm_pruning/blob/58e27a0c126cd31458c6ef73e6dc369e67535a4a/docs/composition_validation_plan.md) |
| Seed/TinyLlama roadmap | [Experiment plan](https://github.com/jaworekk85/llm_pruning/blob/58e27a0c126cd31458c6ef73e6dc369e67535a4a/docs/experiment_plan.md) |
| Earlier paper assessment | [Readiness plan](https://github.com/jaworekk85/llm_pruning/blob/58e27a0c126cd31458c6ef73e6dc369e67535a4a/docs/paper_readiness_plan.md) |
| Earlier result labels and thesis | [Result index](https://github.com/jaworekk85/llm_pruning/blob/58e27a0c126cd31458c6ef73e6dc369e67535a4a/docs/paper_result_index.md) |
| Earlier runtime notes and measurements | [Experiment log](https://github.com/jaworekk85/llm_pruning/blob/58e27a0c126cd31458c6ef73e6dc369e67535a4a/docs/experiment_log.md) |
| Full ablation, metrics and MC methodology notes (merged 2026-11-29) | [ablation](https://github.com/jaworekk85/llm_pruning/blob/adc6906445311e3fbae0ba202c3748101ae5f78d/docs/ablation.md), [metrics](https://github.com/jaworekk85/llm_pruning/blob/adc6906445311e3fbae0ba202c3748101ae5f78d/docs/metrics.md), [MC](https://github.com/jaworekk85/llm_pruning/blob/adc6906445311e3fbae0ba202c3748101ae5f78d/docs/mc_evaluation_methodology.md) |
| ICCV chronological run log (2026-12-04, per-run detail) | [ICCV project](https://github.com/jaworekk85/llm_pruning/blob/993679fa34fffce9d9823c3950e86e50c8935f96/docs/projects/iccv2027.md) |
| Earlier 2026-10-11 prediction-candidate literature review | [Review](literature_novelty_review_2026-10-11.md) (kept in place; cited by the main audit) |

Offline retrieval: `git show <commit>:<path>`; inspect only the relevant lines.
A full clone contains this history; a shallow clone may need to fetch the commit.
Historical assessments are not current scientific evidence. Raw ignored `results/`
remain local and require separate transfer; Git history does not back them up.

## Housekeeping

Environment (`.venv/`) and `results/` dominate disk; both are ignored by Git and not
backed up by it. Do not rewrite history or refactor merely to reduce reading cost.
