"""Synthetic attribute-binding benchmark: constituents, binding and a binding-free control.

One source group = one scene of ``n`` objects with distinct shapes and distinct colours,
plus one target object. Every group yields the same eight probes (``VARIANTS``):

* constituents (no binding needed): is the target's shape present / an absent shape,
  is its colour present / an absent colour;
* binding: the true conjunction (target colour + shape) and a binding lure (another
  object's colour + the target's shape: both features present, but unbound), plus
  "What color is the <shape>?" in the full scene;
* control: the same colour question on an image holding the target object alone.

Splits are assigned to source groups before probes are made (no scene crosses splits).
Records store the scene specification; images are rendered by ``llm_pruning.scenes``.
Every gold answer is recomputed from its scene by ``validate_records``.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from llm_pruning.scenes import COLORS, RENDERER_VERSION, Scene, SceneObject, render_scene, sample_positions

# v1 included the diamond, a rotated square that the dense model confuses with squares
# (lure errors were shape confusion, not binding); v2 replaces it with a cross.
SHAPE_SETS = {"binding_scenes_v1": ("circle", "square", "triangle", "diamond", "star"),
              "binding_scenes_v2": ("circle", "square", "triangle", "star", "cross")}
BENCHMARK_VERSION = "binding_scenes_v2"
SPLITS = ("discovery", "validation", "test")
VARIANTS = ("shape_present", "shape_absent", "color_present", "color_absent",
            "conjunction_true", "conjunction_lure", "color_query", "color_query_isolated")
PROBE_KIND = {"shape_present": "constituent", "shape_absent": "constituent", "color_present": "constituent",
              "color_absent": "constituent", "conjunction_true": "binding", "conjunction_lure": "binding",
              "color_query": "binding", "color_query_isolated": "control"}
EXPECTED_YES_NO = {"shape_present": "yes", "shape_absent": "no", "color_present": "yes", "color_absent": "no",
                   "conjunction_true": "yes", "conjunction_lure": "no"}
YES_NO_SUFFIX = " Answer with yes or no."
COLOR_SUFFIX = " Answer with one word."
SPLIT_SEED_OFFSET = {"discovery": 0, "validation": 1, "test": 2}


def dataset_info(version=BENCHMARK_VERSION):
    if version not in SHAPE_SETS:
        raise ValueError(f"Unknown benchmark version: {version}")
    return {"benchmark_version": version, "renderer_version": RENDERER_VERSION, "shapes": list(SHAPE_SETS[version])}


def _article(word):
    return "an" if word[0] in "aeiou" else "a"


def make_scene(rng, n_objects, *, shapes, width=336, height=336, size=72):
    if not 2 <= n_objects <= min(len(shapes), len(COLORS)) - 1:
        raise ValueError("n_objects must be >= 2 and leave an absent shape and colour")
    shapes = rng.sample(shapes, n_objects)
    colors = rng.sample(sorted(COLORS), n_objects)
    positions = sample_positions(rng, n_objects, width=width, height=height, size=size)
    return Scene(width, height, tuple(SceneObject(s, c, x, y, size) for s, c, (x, y) in zip(shapes, colors, positions)))


def gold_answer(scene, probe, answer_type):
    """Answer implied by the scene: presence of a shape/colour/conjunction, or a shape's colour."""
    if answer_type == "color":
        matches = [o.color for o in scene.objects if o.shape == probe["shape"]]
        if len(matches) != 1:
            raise ValueError("Colour query needs exactly one object of that shape")
        return matches[0]
    present = any(all(getattr(o, k) == v for k, v in probe.items()) for o in scene.objects)
    return "yes" if present else "no"


def group_records(scene, target, *, split, group_id, rng, shapes):
    """The eight probes for one scene and target index."""
    if len(scene.objects) < 2:
        raise ValueError("Binding probes need at least two objects")
    obj = scene.objects[target]
    others = [o for i, o in enumerate(scene.objects) if i != target]
    absent_shape = rng.choice([s for s in shapes if s not in {o.shape for o in scene.objects}])
    absent_color = rng.choice([c for c in sorted(COLORS) if c not in {o.color for o in scene.objects}])
    lure_color = rng.choice(others).color
    specs = {
        "shape_present": (f"Is there {_article(obj.shape)} {obj.shape} in the image?", {"shape": obj.shape}),
        "shape_absent": (f"Is there {_article(absent_shape)} {absent_shape} in the image?", {"shape": absent_shape}),
        "color_present": (f"Is there {_article(obj.color)} {obj.color} object in the image?", {"color": obj.color}),
        "color_absent": (f"Is there {_article(absent_color)} {absent_color} object in the image?",
                         {"color": absent_color}),
        "conjunction_true": (f"Is there {_article(obj.color)} {obj.color} {obj.shape} in the image?",
                             {"color": obj.color, "shape": obj.shape}),
        "conjunction_lure": (f"Is there {_article(lure_color)} {lure_color} {obj.shape} in the image?",
                             {"color": lure_color, "shape": obj.shape}),
        "color_query": (f"What color is the {obj.shape}?", {"shape": obj.shape}),
        "color_query_isolated": (f"What color is the {obj.shape}?", {"shape": obj.shape}),
    }
    records = []
    for variant in VARIANTS:
        question, probe = specs[variant]
        image = scene.subset([target]) if variant == "color_query_isolated" else scene
        answer_type = "color" if variant.startswith("color_query") else "yes_no"
        records.append({"id": f"{group_id}.{variant}", "split": split, "source_group_id": group_id,
                        "variant": variant, "probe_kind": PROBE_KIND[variant], "answer_type": answer_type,
                        "question": question + (COLOR_SUFFIX if answer_type == "color" else YES_NO_SUFFIX),
                        "answer": gold_answer(image, probe, answer_type), "probe": probe,
                        "scene": image.to_dict(), "n_objects": len(scene.objects),
                        "target": {"shape": obj.shape, "color": obj.color}})
    return records


def build_records(*, groups_per_split, object_counts=(2, 3, 4), seed=2027, version=BENCHMARK_VERSION):
    shapes = tuple(dataset_info(version)["shapes"])
    if groups_per_split < 1 or not object_counts:
        raise ValueError("Need at least one group and one object count")
    records = []
    for split in SPLITS:
        rng = random.Random(seed * 10 + SPLIT_SEED_OFFSET[split])
        for index in range(groups_per_split):
            n = object_counts[index % len(object_counts)]
            scene = make_scene(rng, n, shapes=shapes)
            group_id = f"{split}.g{index:04d}.n{n}"
            records += group_records(scene, rng.randrange(n), split=split, group_id=group_id, rng=rng, shapes=shapes)
    validate_records(records)
    return records


def validate_records(records):
    """Recompute every gold answer; check completeness, probe roles and split isolation."""
    groups, seen_scenes = {}, {}
    for r in records:
        groups.setdefault(r["source_group_id"], []).append(r)
    for gid, rows in groups.items():
        by_variant = {r["variant"]: r for r in rows}
        if sorted(by_variant) != sorted(VARIANTS) or len(rows) != len(VARIANTS) or len({r["split"] for r in rows}) != 1:
            raise ValueError(f"Incomplete or split-crossing group: {gid}")
        for r in rows:
            if r["answer"] != gold_answer(Scene.from_dict(r["scene"]), r["probe"], r["answer_type"]):
                raise ValueError(f"Gold answer does not follow from the scene: {r['id']}")
        if any(by_variant[v]["answer"] != a for v, a in EXPECTED_YES_NO.items()):
            raise ValueError(f"Probe roles are unbalanced: {gid}")
        scene = Scene.from_dict(by_variant["shape_present"]["scene"])
        if by_variant["conjunction_lure"]["probe"]["color"] not in {o.color for o in scene.objects}:
            raise ValueError(f"Lure colour must be present on another object: {gid}")
        isolated = Scene.from_dict(by_variant["color_query_isolated"]["scene"])
        if len(isolated.objects) != 1 or by_variant["color_query"]["answer"] != by_variant["color_query_isolated"]["answer"]:
            raise ValueError(f"Isolated control must hold only the target: {gid}")
        if seen_scenes.setdefault(scene.fingerprint(), rows[0]["split"]) != rows[0]["split"]:
            raise ValueError(f"Identical scene in two splits: {gid}")
    return len(groups)


def closed_set(record):
    """(gold, alternatives) answer strings for teacher-forced margins (capitalised, no period)."""
    gold = record["answer"].capitalize()
    if record["answer_type"] == "yes_no":
        return gold, ["No" if gold == "Yes" else "Yes"]
    return gold, [c.capitalize() for c in sorted(COLORS) if c != record["answer"]]


def parse_answer(text, answer_type):
    """First word, lower-cased, if it is in the closed answer set; otherwise None (counted wrong)."""
    words = text.strip().lower().replace(".", " ").replace(",", " ").split()
    allowed = {"yes", "no"} if answer_type == "yes_no" else set(COLORS)
    return words[0] if words and words[0] in allowed else None


def record_image(record):
    return render_scene(Scene.from_dict(record["scene"]))


def write_jsonl(path, records):
    with Path(path).open("x", encoding="utf-8", newline="\n") as handle:
        for r in records:
            handle.write(json.dumps(r, sort_keys=True) + "\n")


def load_jsonl(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]
