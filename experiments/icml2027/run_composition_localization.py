"""Where does pruning break the second hop? Logit lens + per-layer restoration (exploratory).

For one pruned condition of a composition screen config (calibration mode, seed, retained
fraction), on the configured split's reference episodes:
1. Logit lens (dense and pruned): per layer, log-probability of the first token of the final
   answer and of the intermediate at the answer position, for A/B/composed/oracle prompts.
   Only episodes whose final and intermediate first tokens differ enter the contrast.
2. Restoration sweep: inside the pruned model, put the dense weights back into one window of
   consecutive decoder layers at a time and re-evaluate A/B/composed/oracle/staged accuracy.
   A window that recovers composed but leaves the (already intact) chain unchanged localizes
   composition-relevant pruning damage. Descriptive: windows interact; one condition only.
"""
from __future__ import annotations

import argparse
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
from experiments.icml2027.run_composition_screen import evaluate_episodes, make_calibration, preflight
from llm_pruning.layer_readout import candidate_logprobs_by_layer
from llm_pruning.models import load_model
from llm_pruning.run_artifacts import RunArtifacts, file_fingerprint
from llm_pruning.short_answers import short_answer_protocol
from llm_pruning.wanda import WandaPruning

READOUT_VARIANTS = ("a", "b", "composed", "oracle")
EVAL_VARIANTS = ("a", "b", "composed", "oracle", "staged")


def first_token(tokenizer, text):
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if not ids:
        raise ValueError(f"Empty tokenization for answer {text!r}")
    return ids[0]


def readout(loaded, episodes, config):
    """Mean per-layer log p(final first token) and log p(intermediate first token) per variant."""
    tok = loaded.tokenizer
    prompts, candidates, keys = [], [], []
    for episode_id, episode in sorted(episodes.items()):
        final = episode["composed"].target
        intermediate = episode["a"].metadata["gold_intermediate"]
        f, i = first_token(tok, final), first_token(tok, intermediate)
        if f == i:
            continue
        for variant in READOUT_VARIANTS:
            prompts.append(episode[variant].prompt)
            candidates.append([f, i])
            keys.append(variant)
    values = candidate_logprobs_by_layer(loaded, prompts, candidates, policy=config.prompt_policy,
                                         batch_size=config.batch_size).numpy()
    out = {}
    for variant in READOUT_VARIANTS:
        rows = values[[k == variant for k in keys]]
        out[variant] = {"episodes": int(rows.shape[0]),
                        "final_logprob": rows[:, :, 0].mean(0).round(4).tolist(),
                        "intermediate_logprob": rows[:, :, 1].mean(0).round(4).tolist(),
                        "final_minus_intermediate": (rows[:, :, 0] - rows[:, :, 1]).mean(0).round(4).tolist(),
                        "final_wins_rate": (rows[:, :, 0] > rows[:, :, 1]).mean(0).round(4).tolist()}
    return out


def accuracy(rows):
    acc = {}
    for variant in EVAL_VARIANTS:
        hits = [row["correct"] for row in rows if row["variant"] == variant]
        acc[variant] = round(float(np.mean(hits)), 4)
    return acc


def run(config, experiment_name, *, mode, seed, retained, window, results_root):
    output = results_root / experiment_name
    if output.exists():
        raise FileExistsError(f"Result directory already exists: {output}")
    if config.revision is None:
        raise ValueError("Pin an immutable model revision")
    if config.split == "test":
        raise ValueError("Localization is exploratory; do not run it on the test split")
    if not 0 < retained < 1 or type(window) is not int or window < 1:
        raise ValueError("retained in (0,1) and a positive integer window required")
    selected, discovery = preflight(config)
    episodes = {k: e for k, e in selected.items() if e["a"].metadata.get("case_role", "reference") == "reference"}
    settings = {**config.to_dict(), "localization": {"mode": mode, "seed": seed, "retained": retained,
                                                     "window": window, "episodes": len(episodes)}}
    with RunArtifacts(output, REPO_ROOT, settings, run_kind="composition_localization",
                      dataset=file_fingerprint(config.dataset_path),
                      calibration_dataset=(file_fingerprint(config.calibration_dataset_path)
                                           if config.calibration_dataset_path else None),
                      model={"identifier": config.model_name, "requested_revision": config.revision}) as run:
        torch.manual_seed(config.seed)
        loaded = load_model(config.model_name, device=config.device, dtype=config.dtype, revision=config.revision,
                            local_files_only=config.local_files_only)
        run.manifest["model"].update(resolved_revision=getattr(loaded.model.config, "_commit_hash", None))
        run.manifest["prompt_protocol"] = short_answer_protocol(loaded.tokenizer, config.prompt_policy)
        batches, ledger = make_calibration(loaded, discovery, config, mode, seed)
        run.write_json("calibration.json", ledger)
        started = time.perf_counter()
        dense_eval = accuracy(evaluate_episodes(loaded, episodes, config))
        dense_lens = readout(loaded, episodes, config)
        sweep = []
        with WandaPruning(loaded.model) as pruning:
            pruning.apply(batches, 1 - retained)
            pruned_eval = accuracy(evaluate_episodes(loaded, episodes, config))
            pruned_lens = readout(loaded, episodes, config)
            layers = len(pruning.groups)
            for start in range(0, layers, window):
                block = list(range(start, min(start + window, layers)))
                with pruning.dense_layers(block):
                    sweep.append({"layers": block, "accuracy": accuracy(evaluate_episodes(loaded, episodes, config))})
        seconds = round(time.perf_counter() - started, 1)
        run.write_json("localization.json", {"dense": {"accuracy": dense_eval, "lens": dense_lens},
                                             "pruned": {"accuracy": pruned_eval, "lens": pruned_lens},
                                             "restoration_sweep": sweep, "seconds": seconds})
        gap = pruned_eval["staged"] - pruned_eval["composed"]
        lines = ["# Composition localization (exploratory, one condition)", "", "Status: complete.",
                 f"Condition: {mode} seed {seed} retained {retained}; {len(episodes)} reference episodes "
                 f"({config.split}); window {window}; {seconds} s.",
                 f"Dense acc: {dense_eval}", f"Pruned acc: {pruned_eval}", "",
                 "Restoring dense weights in one window (composed recovery = share of the staged-composed gap closed):",
                 "", "| Layers | A | B | composed | staged | oracle | recovery |", "|---|---|---|---|---|---|---|"]
        for item in sweep:
            a = item["accuracy"]
            recovery = (a["composed"] - pruned_eval["composed"]) / gap if gap > 0 else float("nan")
            lines.append(f"| {item['layers'][0]}-{item['layers'][-1]} | {a['a']:.2f} | {a['b']:.2f} | "
                         f"{a['composed']:.2f} | {a['staged']:.2f} | {a['oracle']:.2f} | {recovery:+.2f} |")
        lines += ["", "Logit lens per layer (final - intermediate first-token log-prob): localization.json."]
        run.complete(lines[:40] if len(lines) <= 40 else lines[:39] + ["... (see localization.json)"])
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--experiment-name", required=True)
    parser.add_argument("--mode", choices=("composed", "mixed"), default="composed")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--retained", type=float, default=0.4)
    parser.add_argument("--window", type=int, default=1)
    parser.add_argument("--results-root", type=Path, default=REPO_ROOT / "results")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    config = CompositionConfig.load(args.config)
    if args.validate_only:
        selected, discovery = preflight(config)
        refs = sum(e["a"].metadata.get("case_role", "reference") == "reference" for e in selected.values())
        print(f"Valid: {refs} reference episodes ({config.split}); {len(discovery)} discovery episodes; no model loaded.")
        return
    output = run(config, args.experiment_name, mode=args.mode, seed=args.seed, retained=args.retained,
                 window=args.window, results_root=args.results_root)
    print((output / "summary.md").read_text(encoding="utf-8"), end="")


if __name__ == "__main__":
    main()
