"""Standard VQA references for the binding screens: POPE (object presence) and GQA.

Fixed random subsets (``seed``) of pinned Hugging Face parquet files (lmms-lab mirrors):

* POPE adversarial: "Is there a <object> in the image?" on COCO, half yes / half no,
  absent objects chosen among frequent co-occurrers. Scored as accuracy plus d' and
  criterion (signal = "yes"): a general yes-bias shows up here.
* GQA testdev-balanced: short-answer questions on Visual Genome images, exact match after
  normalization (lower case, no punctuation or articles).

Images are downscaled so the longer side is at most ``max_side`` (aspect ratio kept).
"""
from __future__ import annotations

import io
import random
import re

POPE = {"repo": "lmms-lab/POPE", "revision": "4db1276663dfa5eb8ad16a52d24c31a09e470896",
        "file": "Full/adversarial-00000-of-00001.parquet"}
GQA = {"repo": "lmms-lab/GQA", "revision": "a6e72d6e1b912da88af8b2f9eba05d5ea8ec2dd8",
       "instructions": "testdev_balanced_instructions/testdev-00000-of-00001.parquet",
       "images": "testdev_balanced_images/testdev-00000-of-00001.parquet"}
POPE_SUFFIX = " Answer with yes or no."
GQA_SUFFIX = " Answer the question using a single word or phrase."
_ARTICLES = {"a", "an", "the"}


def normalize(text):
    words = re.sub(r"[^\w\s]", " ", text.lower()).split()
    return " ".join(w for w in words if w not in _ARTICLES)


def first_yes_no(text):
    words = normalize(text).split()
    return words[0] if words and words[0] in ("yes", "no") else None


def _image(value, max_side):
    from PIL import Image

    data = value["bytes"] if isinstance(value, dict) else value
    image = Image.open(io.BytesIO(data)).convert("RGB")
    image.thumbnail((max_side, max_side))
    return image


def _sample(rows, n, seed):
    if n > len(rows):
        raise ValueError(f"Requested {n} items from {len(rows)}")
    return random.Random(seed).sample(rows, n)


def load_pope(path, n, *, seed=2027, max_side=448):
    import pyarrow.parquet as pq

    rows = pq.read_table(path, columns=["question_id", "question", "answer", "image"]).to_pylist()
    items = []
    for r in sorted(_sample(rows, n, seed), key=lambda r: str(r["question_id"])):
        answer = normalize(r["answer"])
        if answer not in ("yes", "no"):
            raise ValueError(f"POPE answer must be yes/no: {r['answer']}")
        items.append({"benchmark": "pope", "id": f"pope.{r['question_id']}", "question": r["question"].strip() + POPE_SUFFIX,
                      "answer": answer, "image": _image(r["image"], max_side)})
    return items


def load_gqa(instructions_path, images_path, n, *, seed=2027, max_side=448):
    import pyarrow.parquet as pq

    rows = pq.read_table(instructions_path, columns=["id", "imageId", "question", "answer"]).to_pylist()
    chosen = sorted(_sample(rows, n, seed), key=lambda r: str(r["id"]))
    needed = {r["imageId"] for r in chosen}
    images = {}
    for r in pq.read_table(images_path, columns=["id", "image"]).to_pylist():
        if r["id"] in needed:
            images[r["id"]] = r["image"]
    missing = needed - set(images)
    if missing:
        raise ValueError(f"GQA images missing: {sorted(missing)[:3]}")
    return [{"benchmark": "gqa", "id": f"gqa.{r['id']}", "question": r["question"].strip() + GQA_SUFFIX,
             "answer": normalize(r["answer"]), "image": _image(images[r["imageId"]], max_side)} for r in chosen]


def score(item, text):
    """(parsed, correct): POPE parses the first yes/no word; GQA uses normalized exact match."""
    if item["benchmark"] == "pope":
        parsed = first_yes_no(text)
    else:
        parsed = normalize(text)
    return parsed, int(parsed == item["answer"])
