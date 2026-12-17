"""Does pruning make composition run out of depth? Back-patching test (exploratory).

For one pruned condition of a composition screen config (calibration mode, seed, retained
fraction), on the configured split's reference episodes, in the dense and in the pruned model:
the last-position output of a later decoder layer ``source`` is written back as the output of
an earlier layer ``target`` (``source - target`` in ``--gaps``), giving the remaining layers a
second pass over the later representation (Biran et al., 2024). Composed, B and oracle prompts
are regenerated under every patch.

Hypothesis (depth): pruning delays the first hop, so the second hop runs out of layers.
Prediction: back-patching recovers pruning-induced composed failures (dense correct, pruned
wrong), more than it recovers the dense model's own failures, while B/oracle barely change.
Control: the same patch taken from another episode (``--control-gap``), which injects a
later-layer state without the episode's own partial computation. Pairs are swept on the same
split as they are reported: a chosen pair must be frozen and confirmed on another split.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
for path in (REPO_ROOT, REPO_ROOT / "src"):
    sys.path.insert(0, str(path))

from experiments.icml2027.composition_config import CompositionConfig
from experiments.icml2027.run_composition_screen import apply_compression, make_calibration, preflight
from llm_pruning.layer_patching import (decoder_layers, generate_backpatched, generate_patched,
                                        last_position_layer_outputs)
from llm_pruning.linked_tasks import decision
from llm_pruning.models import load_model
from llm_pruning.run_artifacts import RunArtifacts, file_fingerprint
from llm_pruning.short_answers import generate_short_answers, short_answer_protocol
from llm_pruning.wanda import WandaPruning

VARIANTS = ("composed", "b", "oracle")
FIELDS = ["model_state", "patch", "target", "source", "acc_composed", "acc_b", "acc_oracle",
          "composed_fixed_of_failures", "composed_broken_of_correct", "composed_fixed_of_pruning_induced",
          "composed_echo_intermediate", "failures", "pruning_induced"]


def pairs(layers, gaps, stride):
    return [(t, t + g) for g in gaps for t in range(0, layers, stride) if t + g < layers]


def score(records, outputs):
    rows = [decision(r, text) for r, text in zip(records, outputs, strict=True)]
    correct = np.array([bool(row["correct"]) for row in rows])
    echo = np.array([str(row["prediction"]) == str(r.metadata["gold_intermediate"]) and not row["correct"]
                     for r, row in zip(records, rows, strict=True)])
    return correct, echo


def random_like_means(means, variant, seed):
    """Per variant: a random Gaussian direction with the norm of that variant's mean state (fixed seed)."""
    generator = torch.Generator().manual_seed(int(seed))
    vectors = {}
    for v, mean in means.items():
        direction = torch.randn(mean.shape, generator=generator, dtype=torch.float32)
        vectors[v] = (direction / direction.norm() * mean.float().norm()).to(mean.dtype)
    return torch.stack([vectors[v] for v in variant])


def shuffled_like_means(means, variant, seed):
    """Per variant: the mean state with its hidden dimensions permuted (same norm and value distribution)."""
    generator = torch.Generator().manual_seed(int(seed) + 1)
    vectors = {v: mean[torch.randperm(mean.numel(), generator=generator)] for v, mean in means.items()}
    return torch.stack([vectors[v] for v in variant])


def sweep_state(loaded, records, config, plan, *, batch_size, control_gap, dense_correct=None, per_episode=None,
                state="dense", controls=False, foreign=None, transfer=None):
    """Baseline plus every planned patch; returns (rows, baseline correctness per variant)."""
    prompts = [r.prompt for r in records]
    kwargs = {"policy": config.prompt_policy, "batch_size": batch_size, "max_new_tokens": config.max_new_tokens}
    variant = np.array([r.metadata["variant"] for r in records])
    base, base_echo = score(records, generate_short_answers(loaded, prompts, **kwargs))
    states = last_position_layer_outputs(loaded, prompts, policy=config.prompt_policy, batch_size=batch_size)
    # Control permutation: each prompt takes the patch of the next episode of the same variant.
    order = np.arange(len(records))
    for v in VARIANTS:
        idx = np.flatnonzero(variant == v)
        order[idx] = np.roll(idx, -1)
    composed = variant == "composed"
    fail = composed & ~base
    induced = None if dense_correct is None else dense_correct & ~base

    def row(patch, target, source, correct, echo):
        out = {"patch": patch, "target": target, "source": source,
               **{f"acc_{v}": round(float(correct[variant == v].mean()), 4) for v in VARIANTS},
               "composed_fixed_of_failures": round(float(correct[fail].mean()), 4) if fail.any() else None,
               "composed_broken_of_correct": round(float((~correct[composed & base]).mean()), 4),
               "composed_echo_intermediate": round(float(echo[composed].mean()), 4),
               "failures": int(fail.sum())}
        if induced is not None:
            mask = composed & induced
            out["composed_fixed_of_pruning_induced"] = round(float(correct[mask].mean()), 4) if mask.any() else None
            out["pruning_induced"] = int(mask.sum())
        return out

    def keep(patch, target, source, correct):
        if per_episode is not None:
            per_episode.extend({"model_state": state, "patch": patch, "target": target, "source": source,
                                "record_id": r.id, "source_group_id": r.metadata["source_group_id"],
                                "variant": r.metadata["variant"], "correct": bool(c)}
                               for r, c in zip(records, correct, strict=True))

    rows = [row("none", None, None, base, base_echo)]
    keep("none", None, None, base)
    for target, source in plan:
        for patch, source_order in (("own", None), ("other_episode", order)):
            if patch == "other_episode" and control_gap is not None and source - target != control_gap:
                continue
            outputs = generate_backpatched(loaded, prompts, states, target=target, source=source,
                                           source_order=source_order, **kwargs)
            correct, echo = score(records, outputs)
            rows.append(row(patch, target, source, correct, echo))
            keep(patch, target, source, correct)
        if not controls:
            continue
        # Mechanism controls (frozen pairs): which property of the patch matters?
        b_index = {r.metadata["episode_id"]: i for i, r in enumerate(records) if r.metadata["variant"] == "b"}
        same_episode_b = [b_index[r.metadata["episode_id"]] for r in records]
        means = {v: states[variant == v, source].mean(0) for v in VARIANTS}
        options = {
            "mean_state": torch.stack([means[v] for v in variant]),        # one shared vector per variant
            "other_episode_same_layer": states[order, target],              # no extra depth
            "same_episode_b_prompt": states[same_episode_b, source],        # single-hop prompt, same facts
            # Is it the later layer's content, or any vector of that size? (norm-matched controls)
            "mean_state_same_layer": torch.stack([states[variant == v, target].mean(0) for v in variant]),
            "random_norm_matched": random_like_means(means, variant, target + 1000 * source),
            "mean_state_shuffled_dims": shuffled_like_means(means, variant, target + 1000 * source),
        }
        if foreign is not None:
            options["foreign_task_mean"] = foreign[:, source].mean(0)       # another task family
        for name, (t_states, t_variant) in (transfer or {}).items():
            # Held-out vector: per-variant (or composed-only) means estimated on other prompts.
            t_means = {v: t_states[t_variant == v, source].mean(0) for v in set(t_variant.tolist())}
            options[name] = torch.stack([t_means.get(v, t_means["composed"]) for v in variant])
        for patch, vectors in options.items():
            outputs = generate_patched(loaded, prompts, target, vectors, **kwargs)
            correct, echo = score(records, outputs)
            rows.append(row(patch, target, source, correct, echo))
            keep(patch, target, source, correct)
    return rows, base


def config_states(loaded, other_config, batch_size, variants=VARIANTS):
    """Last-position layer outputs (and variant labels) of another config's reference prompts."""
    if other_config.split == "test":
        raise ValueError("Never estimate patch vectors on the test split")
    selected, _ = preflight(other_config)
    records = [e[v] for _, e in sorted(selected.items()) if e["a"].metadata.get("case_role", "reference") == "reference"
               for v in variants]
    states = last_position_layer_outputs(loaded, [r.prompt for r in records], policy=other_config.prompt_policy,
                                         batch_size=batch_size)
    return states, np.array([r.metadata["variant"] for r in records])


def foreign_states(loaded, foreign_config, batch_size):
    """Last-position layer outputs of another task family's composed prompts (its own prompt policy)."""
    selected, _ = preflight(foreign_config)
    prompts = [e["composed"].prompt for _, e in sorted(selected.items())
               if e["a"].metadata.get("case_role", "reference") == "reference"]
    return last_position_layer_outputs(loaded, prompts, policy=foreign_config.prompt_policy, batch_size=batch_size)


CONFIRMATION_PATCHES = ("own", "other_episode", "mean_state", "other_episode_same_layer", "same_episode_b_prompt",
                        "mean_state_same_layer", "random_norm_matched", "mean_state_shuffled_dims",
                        "heldout_mean_state", "heldout_foreign_task_mean")


def backpatch_protocol(config, *, mode, seeds, retained, pairs, vector_config, foreign_vector_config, batch_size):
    """Everything a test back-patching run must match: screen protocol, patch settings, vectors, code."""
    if not pairs or vector_config is None or vector_config.split != "discovery":
        raise ValueError("A frozen back-patching protocol needs pairs and a discovery vector config")
    if foreign_vector_config is not None and foreign_vector_config.split != "discovery":
        raise ValueError("Foreign vectors must come from discovery")
    code = {name: file_fingerprint(REPO_ROOT / name)["sha256"] for name in
            ("experiments/icml2027/run_composition_backpatch.py", "src/llm_pruning/layer_patching.py",
             "experiments/icml2027/compute_composition_margins.py")}

    def vectors(other):
        if other is None:
            return None
        return {"split": other.split, **{k: v for k, v in other.protocol().items() if k != "chosen_on_split"}}

    return {"schema_version": 1, "kind": "composition_backpatch", "screen": config.protocol(), "mode": mode,
            "seeds": sorted(int(s) for s in seeds), "retained": retained, "pairs": [list(p) for p in pairs],
            "vector_config": vectors(vector_config), "foreign_vector_config": vectors(foreign_vector_config),
            "generation_batch_size": batch_size, "implementation_sha256": code}


def run(config, experiment_name, *, mode, seed, retained, gaps, stride, control_gap, batch_size, results_root,
        fixed_pairs=None, foreign_config=None, vector_config=None, foreign_vector_config=None,
        backpatch_protocol_path=None):
    output = results_root / experiment_name
    if output.exists():
        raise FileExistsError(f"Result directory already exists: {output}")
    if config.revision is None:
        raise ValueError("Pin an immutable model revision")
    if config.split == "test":
        # Confirmation only: everything must match a protocol frozen on validation before test was opened.
        if backpatch_protocol_path is None or foreign_config is not None:
            raise ValueError("Test back-patching needs a frozen --backpatch-protocol and no exploratory controls")
        frozen = json.loads(Path(backpatch_protocol_path).read_text(encoding="utf-8"))
        current = backpatch_protocol(config, mode=mode, seeds=frozen.get("seeds", []), retained=retained,
                                     pairs=fixed_pairs, vector_config=vector_config,
                                     foreign_vector_config=foreign_vector_config, batch_size=batch_size)
        if frozen != current or seed not in frozen["seeds"]:
            raise ValueError("Test back-patching run differs from the frozen protocol")
    quantized = bool(getattr(config, "quantizer", None)) and bool(config.bits)
    if quantized and len(config.bits) != 1:
        raise ValueError("Back-patching a quantized model needs exactly one bit width in the config")
    if (not quantized and not 0 < retained < 1) or not gaps or any(type(g) is not int or g < 1 for g in gaps) \
            or stride < 1:
        raise ValueError("retained in (0,1) (pruning), positive integer gaps and stride required")
    if fixed_pairs is not None:
        control_gap = None  # frozen pairs: other-episode control for every pair
    elif control_gap not in gaps:
        raise ValueError("control_gap must be one of the gaps")
    selected, discovery = preflight(config)
    episodes = {k: e for k, e in selected.items() if e["a"].metadata.get("case_role", "reference") == "reference"}
    records = [e[v] for _, e in sorted(episodes.items()) for v in VARIANTS]
    settings = {**config.to_dict(), "backpatch": {"mode": mode, "seed": seed, "retained": retained, "gaps": gaps,
                                                  "fixed_pairs": fixed_pairs,
                                                  "foreign_config": None if foreign_config is None else
                                                  foreign_config.to_dict(),
                                                  "vector_config": None if vector_config is None else
                                                  vector_config.to_dict(),
                                                  "foreign_vector_config": None if foreign_vector_config is None
                                                  else foreign_vector_config.to_dict(),
                                                  "stride": stride, "control_gap": control_gap,
                                                  "generation_batch_size": batch_size, "episodes": len(episodes),
                                                  "backpatch_protocol": (None if backpatch_protocol_path is None else
                                                                         file_fingerprint(backpatch_protocol_path))}}
    with RunArtifacts(output, REPO_ROOT, settings, run_kind="composition_backpatch",
                      dataset=file_fingerprint(config.dataset_path),
                      calibration_dataset=(file_fingerprint(config.calibration_dataset_path)
                                           if config.calibration_dataset_path else None),
                      model={"identifier": config.model_name, "requested_revision": config.revision}) as run_:
        torch.manual_seed(config.seed)
        loaded = load_model(config.model_name, device=config.device, dtype=config.dtype, revision=config.revision,
                            local_files_only=config.local_files_only)
        run_.manifest["model"].update(resolved_revision=getattr(loaded.model.config, "_commit_hash", None))
        run_.manifest["prompt_protocol"] = short_answer_protocol(loaded.tokenizer, config.prompt_policy)
        layers = len(decoder_layers(loaded.model))
        plan = pairs(layers, gaps, stride) if fixed_pairs is None else list(fixed_pairs)
        if any(not 0 <= t < src < layers for t, src in plan):
            raise ValueError("Each pair needs 0 <= target < source < layers")
        batches, ledger = make_calibration(loaded, discovery, config, mode, seed)
        run_.write_json("calibration.json", ledger)
        started = time.perf_counter()
        per_episode = []
        common = {"batch_size": batch_size, "control_gap": control_gap, "per_episode": per_episode}
        controls = fixed_pairs is not None
        if foreign_config is not None and not controls:
            raise ValueError("foreign_config requires frozen pairs")
        foreign = foreign_states(loaded, foreign_config, batch_size) if foreign_config is not None else None
        common.update(controls=controls)
        if (vector_config or foreign_vector_config) is not None and not controls:
            raise ValueError("held-out vectors require frozen pairs")

        def transfers():
            out = {}
            if vector_config is not None:
                out["heldout_mean_state"] = config_states(loaded, vector_config, batch_size)
            if foreign_vector_config is not None:
                out["heldout_foreign_task_mean"] = config_states(loaded, foreign_vector_config, batch_size,
                                                                 variants=("composed",))
            return out

        dense_rows, dense_base = sweep_state(loaded, records, config, plan, foreign=foreign, transfer=transfers(),
                                             **common)
        # "pruned" rows denote the compressed model: Wanda at `retained`, or the config's quantizer at one bit width.
        compression = (apply_compression(config, loaded.model, batches, None, config.bits[0], seed) if quantized
                       else contextlib.nullcontext())
        with compression as quant, (contextlib.nullcontext() if quantized else WandaPruning(loaded.model)) as pruning:
            report = quant[1] if quantized else pruning.apply(batches, 1 - retained)
            composed = np.array([r.metadata["variant"] == "composed" for r in records])
            pruned_foreign = foreign_states(loaded, foreign_config, batch_size) if foreign_config is not None else None
            pruned_rows, pruned_base = sweep_state(loaded, records, config, plan, dense_correct=dense_base,
                                                   state="pruned", foreign=pruned_foreign, transfer=transfers(),
                                                   **common)
            run_.write_json("pruning_report.json", report)
        seconds = round(time.perf_counter() - started, 1)
        rows = [{"model_state": "dense", **r} for r in dense_rows] + [{"model_state": "pruned", **r} for r in pruned_rows]
        with (output / "backpatch.csv").open("x", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        with (output / "episodes.csv").open("x", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(per_episode[0]))
            writer.writeheader()
            writer.writerows(per_episode)
        lines = summary_lines(config, episodes, mode, seed, retained, seconds, dense_rows, pruned_rows, control_gap)
        run_.complete(lines, record_count=len(rows), pairs=len(plan), seconds=seconds,
                      pruning_induced=int((composed & dense_base & ~pruned_base).sum()))
    return output


def summary_lines(config, episodes, mode, seed, retained, seconds, dense_rows, pruned_rows, control_gap):
    def fmt(value):
        return "-" if value is None else f"{value:.2f}"

    lines = ["# Composition back-patching (exploratory, one condition)", "", "Status: complete.",
             f"Condition: {mode} seed {seed} " + (f"{config.quantizer} {config.bits[0]}-bit" if config.bits
                                                  else f"retained {retained}") + f"; {len(episodes)} reference episodes ({config.split}); "
             f"{seconds} s. Pairs swept and reported on the same split.", ""]
    for name, rows in (("dense", dense_rows), ("pruned", pruned_rows)):
        base = rows[0]
        own = [r for r in rows if r["patch"] == "own"]
        best = sorted(own, key=lambda r: -r["acc_composed"])[:5] + [r for r in rows if r["patch"] not in
                                                                    ("none", "own", "other_episode")]
        control = [r for r in rows if r["patch"] == "other_episode"]
        same_gap = [r for r in own if control_gap is None or r["source"] - r["target"] == control_gap]
        lines += [f"**{name}**: no patch composed {base['acc_composed']:.2f}, B {base['acc_b']:.2f}, oracle "
                  f"{base['acc_oracle']:.2f}; composed failures {base['failures']}"
                  + (f", pruning-induced {base.get('pruning_induced')}" if name == "pruned" else "")
                  + f"; echo intermediate {base['composed_echo_intermediate']:.2f}.",
                  f"Gap {control_gap or 'all frozen'}, mean over pairs: own composed {np.mean([r['acc_composed'] for r in same_gap]):.2f} "
                  f"vs other-episode {np.mean([r['acc_composed'] for r in control]):.2f}.",
                  "", "| target→source (patch) | composed | B | oracle | fixed/failures | fixed/pruning-induced | broken | echo |",
                  "|---|---|---|---|---|---|---|---|"]
        lines += [f"| {r['target']}→{r['source']} ({r['patch']}) | {r['acc_composed']:.2f} | {r['acc_b']:.2f} | {r['acc_oracle']:.2f} | "
                  f"{fmt(r['composed_fixed_of_failures'])} | {fmt(r.get('composed_fixed_of_pruning_induced'))} | "
                  f"{r['composed_broken_of_correct']:.2f} | {r['composed_echo_intermediate']:.2f} |" for r in best]
        lines.append("")
    lines.append("Full grid: backpatch.csv. Descriptive; best pairs are selected on this split.")
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--experiment-name", required=True)
    parser.add_argument("--mode", choices=("composed", "mixed"), default="composed")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--retained", type=float, default=0.4)
    parser.add_argument("--gaps", type=int, nargs="+", default=[2, 4, 6, 8])
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--control-gap", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--pairs", nargs="+", default=None, metavar="T:S",
                        help="Frozen target:source pairs (confirmation) instead of the gap sweep.")
    parser.add_argument("--vector-config", type=Path, default=None,
                        help="Same task on held-out prompts (e.g. discovery): its per-variant mean state is a patch.")
    parser.add_argument("--foreign-vector-config", type=Path, default=None,
                        help="Another task on held-out prompts: its mean composed state is a patch.")
    parser.add_argument("--foreign-config", type=Path, default=None,
                        help="Another task family's config: its mean composed state is a control patch.")
    parser.add_argument("--backpatch-protocol", type=Path, default=None,
                        help="Frozen protocol JSON; required (and checked) on the test split.")
    parser.add_argument("--freeze-backpatch-protocol", type=Path, default=None,
                        help="Write the frozen protocol from a validation config (no model run); needs --pairs, "
                             "--vector-config and --seeds.")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Mask seeds allowed by a frozen protocol.")
    parser.add_argument("--results-root", type=Path, default=REPO_ROOT / "results")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    config = CompositionConfig.load(args.config)
    pairs = None if args.pairs is None else [tuple(map(int, p.split(":"))) for p in args.pairs]
    if args.freeze_backpatch_protocol is not None:
        if config.split != "validation" or args.seeds is None:
            raise ValueError("Freeze from a validation config with --seeds")
        load = lambda p: None if p is None else CompositionConfig.load(p)  # noqa: E731
        protocol = backpatch_protocol(config, mode=args.mode, seeds=args.seeds, retained=args.retained, pairs=pairs,
                                      vector_config=load(args.vector_config),
                                      foreign_vector_config=load(args.foreign_vector_config), batch_size=args.batch_size)
        with args.freeze_backpatch_protocol.open("x", encoding="utf-8") as handle:
            json.dump(protocol, handle, indent=2, allow_nan=False)
            handle.write("\n")
        print(f"Frozen back-patching protocol: {args.freeze_backpatch_protocol}")
        return
    if args.validate_only:
        if args.foreign_config is not None:
            preflight(CompositionConfig.load(args.foreign_config))
        selected, _ = preflight(config)
        refs = sum(e["a"].metadata.get("case_role", "reference") == "reference" for e in selected.values())
        print(f"Valid: {refs} reference episodes ({config.split}); variants {VARIANTS}; no model loaded.")
        return
    output = run(config, args.experiment_name, mode=args.mode, seed=args.seed, retained=args.retained,
                 gaps=args.gaps, stride=args.stride, control_gap=args.control_gap, batch_size=args.batch_size,
                 results_root=args.results_root,
                 fixed_pairs=pairs, backpatch_protocol_path=args.backpatch_protocol,
                 foreign_config=None if args.foreign_config is None else CompositionConfig.load(args.foreign_config),
                 vector_config=None if args.vector_config is None else CompositionConfig.load(args.vector_config),
                 foreign_vector_config=(None if args.foreign_vector_config is None
                                        else CompositionConfig.load(args.foreign_vector_config)))
    print((output / "summary.md").read_text(encoding="utf-8"), end="")


if __name__ == "__main__":
    main()
