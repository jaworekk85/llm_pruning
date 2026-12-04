"""Real-image caption pairs for binding (swapped attributes) and its control (replaced attribute).

Each item is one natural image with a true caption and a hard negative:

* binding: SugarCrepe swap-att / ARO VG-Attribution (image cropped to the two-object
  region, as in ARO). The negative swaps attributes between objects: every word is
  grounded in the image, only the assignment is wrong (the synthetic lure's analogue).
* control: SugarCrepe replace-att. The negative names an attribute that is not in the
  image: attribute perception alone rejects it, no binding needed.

Both captions are asked as yes/no questions ("Does this caption describe the image?")
and scored by the next-token log-probability of "Yes" minus "No" (one forward pass).
Fixed random subsets (``seed``); images downscaled to ``max_side``.
"""
from __future__ import annotations

import io
import random

QUESTION = 'Does this caption describe the image: "{caption}"? Answer yes or no.'
CANDIDATES = ("Yes", "No")
FORMATS = ("sugarcrepe", "aro")


def _image(value, max_side, box=None):
    from PIL import Image

    data = value["bytes"] if isinstance(value, dict) else value
    image = Image.open(io.BytesIO(data)).convert("RGB")
    if box is not None:  # ARO evaluates the region holding both objects (x, y, w, h).
        image = image.crop((box["x"], box["y"], box["x"] + box["w"], box["y"] + box["h"]))
    image.thumbnail((max_side, max_side))
    return image


def _pairs(table_rows, fmt):
    """(true caption, negative caption, image field, crop box or None) per row, per source format."""
    if fmt == "sugarcrepe":  # tested_labels = [true, negative]
        return [(r["tested_labels"][0], r["tested_labels"][1], r["image"], None) for r in table_rows]
    if fmt == "aro":
        return [(r["true_caption"], r["false_caption"], r["image"], r["bbox"]) for r in table_rows]
    raise ValueError(f"Unknown caption format: {fmt}")


def load_caption_pairs(path, *, source, family, fmt, n, seed=2027, max_side=448):
    import pyarrow.parquet as pq

    if family not in ("binding", "control"):
        raise ValueError("family must be binding or control")
    table = pq.read_table(path)
    indices = list(range(table.num_rows))
    if n is not None:
        if n > len(indices):
            raise ValueError(f"Requested {n} items from {len(indices)}")
        indices = sorted(random.Random(seed).sample(indices, n))
    rows = table.take(indices).to_pylist()
    items = []
    for index, (true, negative, image, box) in zip(indices, _pairs(rows, fmt)):
        true, negative = true.strip(), negative.strip()
        if not true or not negative or true == negative:
            raise ValueError(f"Bad caption pair in {source} row {index}")
        items.append({"source": source, "family": family, "id": f"{source}.{index}", "true": true,
                      "negative": negative, "image": _image(image, max_side, box)})
    return items


def questions(item):
    """(caption role, question) for the two captions of one item."""
    return [("true", QUESTION.format(caption=item["true"])), ("negative", QUESTION.format(caption=item["negative"]))]
