"""Text-prior control for a caption binding screen: blank images, then reanalysis.

Scores every caption of a completed ``run_caption_binding_screen.py`` run with the dense
model on a uniform grey image of the same size (no visual content, same image-token
count). An item is "prior-neutral" when the blank-image yes margin does not favour the
true caption over the negative: language plausibility alone does not solve it. The
screen's decisions are then reanalysed on prior-neutral items only (no recompression).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import fields
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for path in (REPO_ROOT, REPO_ROOT / "src"):
    sys.path.insert(0, str(path))

import torch

from experiments.iccv2027.caption_binding import load_caption_pairs, questions
from experiments.iccv2027.run_binding_screen import _clean
from experiments.iccv2027.run_caption_binding_screen import CaptionBindingConfig, _ci, analyse, source_path
from llm_pruning.run_artifacts import RunArtifacts, file_fingerprint
from llm_pruning.vision_language import load_vision_model, next_token_logprobs

GREY = (128, 128, 128)


def blank_like(image):
    from PIL import Image

    return Image.new("RGB", image.size, GREY)


def screen_config(screen_dir):
    manifest = json.loads((Path(screen_dir) / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "complete":
        raise ValueError("Screen run is not complete")
    data = {k: v for k, v in manifest["config"].items() if k in {f.name for f in fields(CaptionBindingConfig)}}
    return CaptionBindingConfig(**data), manifest


def prior_neutral(blank_rows):
    margins = {}
    for r in blank_rows:
        margins.setdefault(r["id"], {})[r["role"]] = r["blank_margin"]
    return {i for i, m in margins.items() if m["true"] <= m["negative"]}


def run(screen_dir, results_root=REPO_ROOT / "results", loader=load_vision_model):
    screen_dir = Path(screen_dir)
    output = Path(results_root) / f"{screen_dir.name}_textprior"
    if output.exists():
        raise FileExistsError(f"Result directory already exists: {output}")
    config, source = screen_config(screen_dir)
    with RunArtifacts(output, REPO_ROOT, {"screen_dir": str(screen_dir), "grey": GREY, "seed": config.seed}, run_kind="caption_text_prior",
                      source={"screen": screen_dir.name, "decisions": file_fingerprint(screen_dir / "decisions.csv"),
                              "screen_git": source.get("git")},
                      model={"identifier": config.model_name, "requested_revision": config.revision},
                      fixture_run=config.fixture_run) as run_:
        torch.manual_seed(config.seed)
        items = [i for s in config.sources for i in load_caption_pairs(
            source_path(config, s), source=s["source"], family=s["family"], fmt=s["format"], n=s["n"],
            seed=config.seed, max_side=config.max_side)]
        flat = [(item, role, q) for item in items for role, q in questions(item)]
        loaded = loader(config.model_name, device=config.device, dtype=config.dtype, revision=config.revision,
                        local_files_only=config.local_files_only)
        yes, no = config.candidates
        scores = next_token_logprobs(loaded, [blank_like(i["image"]) for i, _, _ in flat], [q for _, _, q in flat],
                                     [yes, no], batch_size=config.batch_size)
        blank = [{"source": i["source"], "family": i["family"], "id": i["id"], "role": role,
                  "blank_margin": s[yes] - s[no]} for (i, role, _), s in zip(flat, scores, strict=True)]
        with (output / "blank_margins.csv").open("x", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(blank[0]))
            writer.writeheader()
            writer.writerows(blank)
        keep = prior_neutral(blank)
        with (screen_dir / "decisions.csv").open(encoding="utf-8") as handle:
            decisions = [{**r, "yes_margin": float(r["yes_margin"]), "says_yes": int(r["says_yes"]),
                          "correct": int(r["correct"])} for r in csv.DictReader(handle)]
        kept = [r for r in decisions if r["id"] in keep]
        counts = {s["source"]: {"items": sum(i["source"] == s["source"] for i in items),
                                "prior_neutral": sum(i["source"] == s["source"] and i["id"] in keep for i in items)}
                  for s in config.sources}
        results = analyse(kept, config)
        run_.write_json("analysis.json", _clean({"counts": counts, "conditions": results}))
        dense = {}
        for r in kept:
            if r["condition"] == "dense":
                dense.setdefault((r["source"], r["id"]), {})[r["role"]] = r["yes_margin"]
        lines = ["# Text-prior control: prior-neutral items (exploratory)", "", "Status: complete.",
                 f"Source screen {screen_dir.name}; grey image of the same size; prior-neutral = blank margin does "
                 "not favour the true caption.", ""]
        for s, c in counts.items():
            pairs = [m["true"] > m["negative"] for (src, _), m in dense.items() if src == s]
            acc = sum(pairs) / len(pairs) if pairs else float("nan")
            lines.append(f"- {s}: {c['prior_neutral']}/{c['items']} prior-neutral; dense pairwise there {acc:.3f}")
        lines += ["", "| Condition | Bind pairwise change | Ctrl pairwise change | Bind-ctrl pairwise | Bind-ctrl d' |",
                  "|---|---|---|---|---|"]
        for c, e in results.items():
            lines.append(f"| {c} | {_ci(e['binding']['pairwise_accuracy_change'], 3)} | "
                         f"{_ci(e['control']['pairwise_accuracy_change'], 3)} | "
                         f"{_ci(e['binding_minus_control_pairwise_accuracy_change'], 3)} | "
                         f"{_ci(e['binding_minus_control_d_prime_change'])} |")
        lines += ["", "Subset chosen from the dense model's blank-image scores only (not from compressed outcomes)."]
        run_.complete(lines[:40], counts=counts)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screen", type=Path, required=True, help="Completed caption screen directory")
    parser.add_argument("--results-root", type=Path, default=REPO_ROOT / "results")
    args = parser.parse_args()
    output = run(args.screen, args.results_root)
    print((output / "summary.md").read_text(encoding="utf-8"), end="")


if __name__ == "__main__":
    main()
