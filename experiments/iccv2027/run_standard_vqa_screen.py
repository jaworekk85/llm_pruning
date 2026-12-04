"""Standard VQA under the same compressions as the binding screen (exploratory reference).

Question: do general benchmarks (POPE presence, GQA short answers) register the damage
that the binding screen finds? Conditions and Wanda calibration (first
``calibration_groups`` discovery scenes of the binding benchmark) match
``run_binding_screen.py``, so each compressed model is the same one. Reports accuracy per
benchmark and, for POPE, d' and criterion (signal = "yes").
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from dataclasses import asdict, dataclass, fields
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for path in (REPO_ROOT, REPO_ROOT / "src"):
    sys.path.insert(0, str(path))

import torch

from experiments.iccv2027.binding_scenes import load_jsonl, validate_records
from experiments.iccv2027.run_binding_screen import (CALIBRATED, BindingScreenConfig, _groups, calibration_batches,
                                                     compressed, condition_name)
from experiments.iccv2027.standard_vqa import GQA, POPE, load_gqa, load_pope, score
from llm_pruning.run_artifacts import RunArtifacts, file_fingerprint
from llm_pruning.signal_detection import scores_from_correct
from llm_pruning.vision_language import generate_vision_answers, load_vision_model

FIELDS = ["condition", "benchmark", "id", "gold", "raw_answer", "parsed", "correct"]


@dataclass(frozen=True)
class StandardVqaConfig:
    name: str
    binding_dataset_path: str
    model_name: str
    revision: str | None = None
    compressions: tuple = ()
    pope_items: int = 500
    gqa_items: int = 500
    max_side: int = 448
    calibration_groups: int = 16
    calibration_batch_size: int = 4
    rtn_group_size: int = 128
    batch_size: int = 8
    max_new_tokens: int = 10
    device: str | None = None
    dtype: str = "auto"
    local_files_only: bool = False
    seed: int = 2027
    fixture_run: bool = False
    data_files: dict | None = None  # Local parquet overrides (tests); otherwise pinned Hub files.

    def __post_init__(self):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,99}", self.name):
            raise ValueError("name must be a simple directory name")
        # Reuse the binding screen's validation of compression specs.
        checked = BindingScreenConfig("check", self.binding_dataset_path, self.model_name,
                                      compressions=self.compressions or None)
        object.__setattr__(self, "compressions", checked.compressions)
        if self.pope_items < 0 or self.gqa_items < 0 or self.pope_items + self.gqa_items == 0:
            raise ValueError("Need some benchmark items")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown config fields: {sorted(unknown)}")
        if not Path(data["binding_dataset_path"]).is_absolute():
            data["binding_dataset_path"] = str((REPO_ROOT / data["binding_dataset_path"]).resolve())
        return cls(**data)


def data_paths(config):
    if config.data_files is not None:
        return {k: Path(v) for k, v in config.data_files.items()}
    from huggingface_hub import hf_hub_download

    get = lambda spec, name: Path(hf_hub_download(spec["repo"], spec[name], repo_type="dataset", revision=spec["revision"],
                                                  local_files_only=config.local_files_only))
    return {"pope": get(POPE, "file"), "gqa_instructions": get(GQA, "instructions"), "gqa_images": get(GQA, "images")}


def load_items(config, paths):
    items = []
    if config.pope_items:
        items += load_pope(paths["pope"], config.pope_items, seed=config.seed, max_side=config.max_side)
    if config.gqa_items:
        items += load_gqa(paths["gqa_instructions"], paths["gqa_images"], config.gqa_items, seed=config.seed,
                          max_side=config.max_side)
    return items


def summarise(rows, condition):
    out = {}
    for bench in dict.fromkeys(r["benchmark"] for r in rows):
        chosen = [r for r in rows if r["condition"] == condition and r["benchmark"] == bench]
        entry = {"n": len(chosen), "accuracy": sum(r["correct"] for r in chosen) / len(chosen)}
        if bench == "pope":
            signal = [r["correct"] for r in chosen if r["gold"] == "yes"]
            noise = [r["correct"] for r in chosen if r["gold"] == "no"]
            entry.update(scores_from_correct(signal, noise))
            entry["yes_rate"] = sum(r["parsed"] == "yes" for r in chosen) / len(chosen)
        out[bench] = entry
    return out


def run(config, results_root=REPO_ROOT / "results"):
    output = Path(results_root) / config.name
    if output.exists():
        raise FileExistsError(f"Result directory already exists: {output}")
    if not config.fixture_run and config.revision is None:
        raise ValueError("Pin an immutable model revision before a pretrained research run")
    binding = load_jsonl(config.binding_dataset_path)
    validate_records(binding)
    calibration = _groups(binding, "discovery", config.calibration_groups)
    paths = data_paths(config)
    dataset = {"binding_calibration": file_fingerprint(Path(config.binding_dataset_path)),
               "pope": {**POPE, **file_fingerprint(paths["pope"])} if config.pope_items else None,
               "gqa": {**GQA, "instructions_sha": file_fingerprint(paths["gqa_instructions"]),
                       "images_sha": file_fingerprint(paths["gqa_images"])} if config.gqa_items else None}
    with RunArtifacts(output, REPO_ROOT, asdict(config), run_kind="standard_vqa_compression_screen", dataset=dataset,
                      model={"identifier": config.model_name, "requested_revision": config.revision},
                      fixture_run=config.fixture_run) as run_:
        random.seed(config.seed)
        torch.manual_seed(config.seed)
        items = load_items(config, paths)
        loaded = load_vision_model(config.model_name, device=config.device, dtype=config.dtype,
                                   revision=config.revision, local_files_only=config.local_files_only)
        run_.manifest["model"].update(resolved_revision=getattr(loaded.model.config, "_commit_hash", None),
                                      device=str(loaded.device), dtype=str(loaded.model.dtype))
        run_.write_json("manifest.json", run_.manifest)
        needs_calibration = any(s["method"] in CALIBRATED for s in config.compressions)
        batches = calibration_batches(loaded, calibration, config.calibration_batch_size) if needs_calibration else None
        images, questions = [i["image"] for i in items], [i["question"] for i in items]

        def answer():
            return generate_vision_answers(loaded, images, questions, batch_size=config.batch_size,
                                           max_new_tokens=config.max_new_tokens)

        rows, reports = [], {}
        for spec in [None, *config.compressions]:
            if spec is None:
                condition, texts = "dense", answer()
            else:
                condition = condition_name(spec)
                with compressed(loaded, spec, batches, config) as reports[condition]:
                    texts = answer()
            for item, text in zip(items, texts, strict=True):
                parsed, correct = score(item, text)
                rows.append({"condition": condition, "benchmark": item["benchmark"], "id": item["id"],
                             "gold": item["answer"], "raw_answer": text.strip(), "parsed": parsed, "correct": correct})
        with (output / "decisions.csv").open("x", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        conditions = list(dict.fromkeys(r["condition"] for r in rows))
        results = {c: summarise(rows, c) for c in conditions}
        run_.write_json("analysis.json", {"by_condition": results, "compression": reports})
        lines = ["# Standard VQA under compression (exploratory)", "", "Status: complete.",
                 f"Model {config.model_name} @ {config.revision}; POPE adversarial {config.pope_items}, "
                 f"GQA testdev-balanced {config.gqa_items} (seed {config.seed}); images <= {config.max_side}px.", "",
                 "| Condition | POPE acc | POPE d' | POPE c | POPE yes-rate | GQA acc |", "|---|---|---|---|---|---|"]
        for c, e in results.items():
            p, g = e.get("pope"), e.get("gqa")
            pope = f"{p['accuracy']:.3f} | {p['d_prime']:.2f} | {p['criterion']:+.2f} | {p['yes_rate']:.3f}" if p else "- | - | - | -"
            lines.append(f"| {c} | {pope} | {g['accuracy']:.3f} |" if g else f"| {c} | {pope} | - |")
        lines += ["", "No intervals; compare with the binding screen of the same conditions (calibration matched)."]
        run_.complete(lines, record_count=len(rows), conditions=conditions)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--results-root", type=Path, default=REPO_ROOT / "results")
    args = parser.parse_args()
    output = run(StandardVqaConfig.load(args.config), args.results_root)
    print((output / "summary.md").read_text(encoding="utf-8"), end="")


if __name__ == "__main__":
    main()
