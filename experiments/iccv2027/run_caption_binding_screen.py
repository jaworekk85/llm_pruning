"""Real-image binding screen: swapped-attribute captions vs replaced-attribute control.

Same compression conditions and Wanda calibration as ``run_binding_screen.py``. Each
caption is a yes/no question scored by log P("Yes") - log P("No") (the "yes margin").
Per condition and family (binding / control):

* d' and criterion c (true caption = signal, negative = noise; "yes" if margin > 0);
* pairwise accuracy: true caption's yes margin above the negative's (criterion-free,
  the usual 2-choice score of these benchmarks).

Changes from dense get item bootstrap intervals, and binding minus control changes are
the contrasts of interest. Exploratory: public benchmark items, no held-out split.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import sys
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for path in (REPO_ROOT, REPO_ROOT / "src"):
    sys.path.insert(0, str(path))

import torch

from experiments.iccv2027.binding_scenes import load_jsonl, validate_records
from experiments.iccv2027.caption_binding import CANDIDATES, FORMATS, load_caption_pairs, questions
from experiments.iccv2027.run_binding_screen import (CALIBRATED, BindingScreenConfig, _clean, _groups, calibration_batches,
                                                     compressed, condition_name)
from llm_pruning.margin_analysis import cluster_bootstrap
from llm_pruning.pinned_data import pinned_file
from llm_pruning.run_artifacts import RunArtifacts, file_fingerprint
from llm_pruning.signal_detection import scores_from_correct
from llm_pruning.vision_language import load_vision_model, next_token_logprobs

FIELDS = ["condition", "source", "family", "id", "role", "yes_margin", "says_yes", "correct"]
FAMILIES = ("binding", "control")


@dataclass(frozen=True)
class CaptionBindingConfig:
    name: str
    binding_dataset_path: str
    model_name: str
    sources: tuple
    revision: str | None = None
    compressions: tuple = ()
    local_data_root: str | None = "results/external_data"
    max_side: int = 448
    calibration_groups: int = 16
    calibration_batch_size: int = 4
    rtn_group_size: int = 128
    batch_size: int = 8
    bootstrap_samples: int = 1000
    device: str | None = None
    dtype: str = "auto"
    local_files_only: bool = False
    seed: int = 2027
    fixture_run: bool = False
    candidates: tuple = CANDIDATES  # Tiny test tokenizers need single-character stand-ins.

    def __post_init__(self):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,99}", self.name):
            raise ValueError("name must be a simple directory name")
        checked = BindingScreenConfig("check", self.binding_dataset_path, self.model_name,
                                      compressions=self.compressions or None)
        object.__setattr__(self, "compressions", checked.compressions)
        sources = tuple(dict(s) for s in self.sources)
        base, hub = {"source", "family", "format", "n"}, {"repo", "revision", "file"}
        for s in sources:
            if set(s) - (base | hub | {"path"}) or not base <= set(s) or not ("path" in s or hub <= set(s)):
                raise ValueError(f"Bad source spec: {s}")
            if s["family"] not in FAMILIES or s["format"] not in FORMATS:
                raise ValueError(f"Bad source family/format: {s}")
        names = [s["source"] for s in sources]
        if not sources or len(set(names)) != len(names) or {s["family"] for s in sources} != set(FAMILIES):
            raise ValueError("Need distinct sources covering both binding and control families")
        object.__setattr__(self, "sources", sources)
        object.__setattr__(self, "candidates", tuple(self.candidates))
        if len(self.candidates) != 2:
            raise ValueError("candidates are (yes, no)")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown config fields: {sorted(unknown)}")
        if not Path(data["binding_dataset_path"]).is_absolute():
            data["binding_dataset_path"] = str((REPO_ROOT / data["binding_dataset_path"]).resolve())
        return cls(**data)


def source_path(config, s):
    if "path" in s:  # Local file (tests); provenance is its fingerprint.
        return Path(s["path"])
    root = config.local_data_root
    root = None if root is None else (Path(root) if Path(root).is_absolute() else REPO_ROOT / root)
    return pinned_file(s["repo"], s["revision"], s["file"], local_root=root, local_files_only=config.local_files_only)


def _family_rows(rows, condition, family, dense):
    out = []
    for r in rows:
        if r["condition"] == condition and r["family"] == family:
            d = dense[(r["id"], r["role"])]
            out.append({"cluster": r["id"], "margin": 0.0, "is_target": r["role"] == "true", "dense_correct": d["correct"],
                        "pruned_correct": r["correct"], "dense_m": d["yes_margin"], "pruned_m": r["yes_margin"],
                        "family": family})
    return out


def _metrics(rows, key):
    """d', c and pairwise accuracy from family rows using dense or compressed values."""
    correct, margin = (("dense_correct", "dense_m") if key == "dense" else ("pruned_correct", "pruned_m"))
    signal = [r[correct] for r in rows if r["is_target"]]
    noise = [r[correct] for r in rows if not r["is_target"]]
    scores = scores_from_correct(signal, noise)
    by_item = {}
    for r in rows:
        by_item.setdefault(r["cluster"], {})[r["is_target"]] = r[margin]
    pairs = [m[True] > m[False] for m in by_item.values() if len(m) == 2]
    scores["pairwise_accuracy"] = sum(pairs) / len(pairs) if pairs else float("nan")
    return scores


def _change(rows, family, metric):
    chosen = [r for r in rows if r["family"] == family]
    if not chosen:
        return float("nan")
    return _metrics(chosen, "pruned")[metric] - _metrics(chosen, "dense")[metric]


_MISSING = {"estimate": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "valid_samples": 0}


def analyse(rows, config):
    """Per condition and family; a family with no rows (e.g. an empty subset) reports NaN."""
    dense = {(r["id"], r["role"]): r for r in rows if r["condition"] == "dense"}
    boot = dict(samples=config.bootstrap_samples, seed=config.seed)
    results = {}
    for condition in dict.fromkeys(r["condition"] for r in rows):
        if condition == "dense":
            continue
        both = [x for f in FAMILIES for x in _family_rows(rows, condition, f, dense)]
        entry = {}
        present = {x["family"] for x in both if x["is_target"]} & {x["family"] for x in both if not x["is_target"]}
        for family in FAMILIES:
            chosen = [x for x in both if x["family"] == family]
            if family not in present:
                entry[family] = {"dense": None, "compressed": None,
                                 **{f"{m}_change": dict(_MISSING) for m in ("d_prime", "criterion", "pairwise_accuracy")}}
                continue
            entry[family] = {"dense": _metrics(chosen, "dense"), "compressed": _metrics(chosen, "pruned"),
                             **{f"{m}_change": cluster_bootstrap(chosen, lambda x, m=m, f=family: _change(x, f, m), **boot)
                                for m in ("d_prime", "criterion", "pairwise_accuracy")}}
        for m in ("d_prime", "pairwise_accuracy"):
            entry[f"binding_minus_control_{m}_change"] = dict(_MISSING) if present != set(FAMILIES) else cluster_bootstrap(
                both, lambda x, m=m: _change(x, "binding", m) - _change(x, "control", m), **boot)
        results[condition] = entry
    return results


def _ci(e, digits=2):
    f = lambda v: "n/a" if v is None or not math.isfinite(v) else f"{v:+.{digits}f}"
    return f"{f(e['estimate'])} [{f(e['ci_low'])}, {f(e['ci_high'])}]"


def run(config, results_root=REPO_ROOT / "results"):
    output = Path(results_root) / config.name
    if output.exists():
        raise FileExistsError(f"Result directory already exists: {output}")
    if not config.fixture_run and config.revision is None:
        raise ValueError("Pin an immutable model revision before a pretrained research run")
    binding = load_jsonl(config.binding_dataset_path)
    validate_records(binding)
    calibration = _groups(binding, "discovery", config.calibration_groups)
    paths = {s["source"]: source_path(config, s) for s in config.sources}
    dataset = {"binding_calibration": file_fingerprint(Path(config.binding_dataset_path)),
               **{s["source"]: {**{k: s.get(k) for k in ("repo", "revision", "file")}, **file_fingerprint(paths[s["source"]])}
                  for s in config.sources}}
    with RunArtifacts(output, REPO_ROOT, asdict(config), run_kind="caption_binding_compression_screen", dataset=dataset,
                      model={"identifier": config.model_name, "requested_revision": config.revision},
                      measurement_definitions={"yes_margin": "log P(yes) - log P(no), next token after the prompt",
                                               "pairwise_accuracy": "yes margin of true caption > negative caption"},
                      fixture_run=config.fixture_run) as run_:
        random.seed(config.seed)
        torch.manual_seed(config.seed)
        items = [i for s in config.sources for i in load_caption_pairs(
            paths[s["source"]], source=s["source"], family=s["family"], fmt=s["format"], n=s["n"], seed=config.seed,
            max_side=config.max_side)]
        flat = [(item, role, q) for item in items for role, q in questions(item)]
        loaded = load_vision_model(config.model_name, device=config.device, dtype=config.dtype,
                                   revision=config.revision, local_files_only=config.local_files_only)
        run_.manifest["model"].update(resolved_revision=getattr(loaded.model.config, "_commit_hash", None),
                                      device=str(loaded.device), dtype=str(loaded.model.dtype))
        run_.write_json("manifest.json", run_.manifest)
        needs_calibration = any(s["method"] in CALIBRATED for s in config.compressions)
        batches = calibration_batches(loaded, calibration, config.calibration_batch_size) if needs_calibration else None
        yes, no = config.candidates

        def margins():
            scores = next_token_logprobs(loaded, [i["image"] for i, _, _ in flat], [q for _, _, q in flat],
                                         [yes, no], batch_size=config.batch_size)
            return [s[yes] - s[no] for s in scores]

        rows, reports = [], {}
        for spec in [None, *config.compressions]:
            if spec is None:
                condition, values = "dense", margins()
            else:
                condition = condition_name(spec)
                with compressed(loaded, spec, batches, config) as reports[condition]:
                    values = margins()
            print(f"{condition} done {time.strftime('%H:%M:%S')}", file=sys.stderr, flush=True)
            for (item, role, _), m in zip(flat, values, strict=True):
                says_yes = int(m > 0)
                rows.append({"condition": condition, "source": item["source"], "family": item["family"], "id": item["id"],
                             "role": role, "yes_margin": m, "says_yes": says_yes,
                             "correct": int(says_yes == (role == "true"))})
        with (output / "decisions.csv").open("x", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        results = analyse(rows, config)
        run_.write_json("analysis.json", _clean({"conditions": results, "compression": reports,
                                          "items": {s["source"]: sum(i["source"] == s["source"] for i in items)
                                                    for s in config.sources}}))
        first = next(iter(results.values()), None)
        lines = ["# Real-image caption binding screen (exploratory)", "", "Status: complete.",
                 f"Model {config.model_name} @ {config.revision}; sources "
                 + ", ".join(f"{s['source']} ({s['family']}, n={s['n']})" for s in config.sources) + ".", ""]
        if first:
            lines += [f"Dense: binding d' {first['binding']['dense']['d_prime']:.2f}, pairwise "
                      f"{first['binding']['dense']['pairwise_accuracy']:.3f}; control d' {first['control']['dense']['d_prime']:.2f}, "
                      f"pairwise {first['control']['dense']['pairwise_accuracy']:.3f}.", ""]
        lines += ["| Condition | Bind d' change | Bind c change | Ctrl d' change | Bind-ctrl d' | Bind-ctrl pairwise |",
                  "|---|---|---|---|---|---|"]
        for c, e in results.items():
            lines.append(f"| {c} | {_ci(e['binding']['d_prime_change'])} | {_ci(e['binding']['criterion_change'])} | "
                         f"{_ci(e['control']['d_prime_change'])} | {_ci(e['binding_minus_control_d_prime_change'])} | "
                         f"{_ci(e['binding_minus_control_pairwise_accuracy_change'], 3)} |")
        lines += ["", "Negative = binding lost more than the control. Item bootstrap; exploratory."]
        run_.complete(lines[:40], record_count=len(rows), conditions=["dense", *results])
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--results-root", type=Path, default=REPO_ROOT / "results")
    args = parser.parse_args()
    output = run(CaptionBindingConfig.load(args.config), args.results_root)
    print((output / "summary.md").read_text(encoding="utf-8"), end="")


if __name__ == "__main__":
    main()
