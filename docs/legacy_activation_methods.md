# Legacy activation, ablation and MC methods

Methods of the earlier TinyLlama/QA-v1/MMLU domain-localization studies. The scripts
still run (`docs/code_map.md`, "Legacy" rows); newer shared tools are
`component_activations.md`, `component_causal_evaluation.md` and `mask_uncertainty.md`.
Earlier results and interpretations are historical, not current evidence. Full
previous texts: `docs/README.md#historical-versions`.

## Activation metrics (`analyze_activations.py`)

Descriptive only; causal evidence needs interventions. For component `c`, domain `d`:

```text
selectivity(c,d) = (mean(c,d) - mean(c,¬d)) / (|mean(c,d)| + |mean(c,¬d)| + eps)
effect_size(c,d) = (mean(c,d) - mean(c,¬d)) / pooled_std(c; d vs ¬d)   # 0.0 if no variability
```

Concentration uses positive scores only: entropy of `p_i = score_i / Σscore`,
normalized by `log(n)` (0 localized, 1 distributed), `effective_components = exp(entropy)`,
top-5% share and Gini. Decodability: leave-one-out nearest-centroid classifier on
per-prompt component means, a dependency-free sanity check. Localization needs
several of these plus causal damage when the selected components are ablated.

## Ablation (`ablate_components.py`, `run_ablation_grid.py`)

Select top-ranked components from an analysis CSV, disable them, and compare loss
with the baseline and repeated random controls. Granularities: `mlp_module` (zero
MLP output), `mlp_neuron` (zero `gate_proj` units), `attention_head` (zero head
vectors before `o_proj`). Outputs: `components.csv`, `losses.csv`, `summary.csv`,
`contrasts.csv`.

```text
delta_loss = ablated_mean_loss - baseline_mean_loss
top_minus_random_delta_loss = top_target_delta - mean(random_control_deltas)
target_specificity_over_other_domains = target_top_delta - mean(other_domain_top_deltas)
```

Prefer answer-target loss (`--loss-scope target`, the default): prompt tokens are context and
only answer tokens are scored. Prompt loss is for legacy smoke tests only. Select on
discovery, evaluate on validation/test, use many controls (≥10).

## Multiple-choice protocol (`evaluate_mc_ablation.py`, importers)

Data: `import_mmlu_mc.py` (selected `cais/mmlu` subjects grouped into astronomy,
math, medicine, politics) and `import_sciq_mc.py` (`allenai/sciq`, domain
`science`), assigned to local discovery/validation/test splits.

Scoring compares candidate continuations rather than generating: `letter` scores
A–D labels, `choice_text` scores full answer text (more informative for TinyLlama
chat). Prompt-pass activations test whether domain information is present; the
answer-token collector teacher-forces a candidate and summarizes answer positions.

Held-out ablation compares top-k discovery components with random controls;
for heads the preferred control is layer-matched. Metrics: `accuracy`,
`correct_loss` (most stable), `margin` (correct vs strongest incorrect choice).
`bootstrap_mc_results.py` resamples validation records and one control repeat;
bootstrapping measures uncertainty in existing evidence and creates none.
