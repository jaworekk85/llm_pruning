"""Exploratory delayed-feedback replay on chronological HuffPost headlines."""

import argparse
from collections import Counter, OrderedDict, defaultdict, deque
from hashlib import blake2b
import json
from pathlib import Path
import random
import re
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from llm_pruning.run_artifacts import RunArtifacts, file_fingerprint


CATEGORIES = ("BUSINESS", "ENTERTAINMENT", "POLITICS", "SPORTS", "TRAVEL", "WELLNESS")
WORD = re.compile(r"\w+")
DIMENSIONS = 512
VALIDATION_START = "2018-01-01"
CONDITIONS = (
    ("fp32_64", np.float32, 64),
    ("fp16_64", np.float16, 64),
    ("fp16_128", np.float16, 128),
    ("fp32_512", np.float32, 512),
)


def load_records(dataset, sample_size, rng):
    category_ids = {name: index for index, name in enumerate(CATEGORIES)}
    records = []
    with dataset.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            headline = " ".join(WORD.findall(row["headline"].casefold()))
            if headline and row["category"] in category_ids:
                records.append((row["date"], headline, category_ids[row["category"]]))
    records.sort()
    seen = set()
    unique = []
    for record in records:
        _, headline, _ = record
        if headline not in seen:
            seen.add(headline)
            unique.append(record)
    # Sampling order breaks ties between headlines published on the same day.
    return sorted(rng.sample(unique, sample_size), key=lambda record: record[0])


def hash_headline(headline):
    feature = np.zeros(DIMENSIONS, dtype=np.float32)
    for word in headline.split():
        hashed = int.from_bytes(blake2b(word.encode(), digest_size=8).digest(), "little")
        feature[hashed % DIMENSIONS] += 1 if hashed >> 63 else -1
    magnitude = np.linalg.norm(feature)
    if magnitude:
        feature /= magnitude
    return feature


def schedule_labels(delays):
    deliveries = defaultdict(list)
    for index, delay in enumerate(delays):
        deliveries[index + delay].append(index)
    return deliveries


def delayed_majority(records, delays):
    deliveries = schedule_labels(delays)
    recent = deque()
    counts = np.zeros(len(CATEGORIES), dtype=np.int64)
    count = correct = 0
    by_label = Counter()
    correct_by_label = Counter()
    for tick, (date, _, label) in enumerate(records):
        for index in deliveries.pop(tick, ()):
            observed = records[index][2]
            if len(recent) == 512:
                counts[recent.popleft()] -= 1
            recent.append(observed)
            counts[observed] += 1
        if date >= VALIDATION_START:
            hit = int(np.argmax(counts)) == label
            count += 1
            correct += hit
            by_label[label] += 1
            correct_by_label[label] += hit
    return {
        "label_window": 512,
        "validation_examples": count,
        "accuracy": correct / count,
        "macro_recall": sum(correct_by_label[label] / n for label, n in by_label.items()) / len(by_label),
    }


def replay(records, delays, dtype, capacity, *, encode=hash_headline, dimensions=DIMENSIONS):
    weights = np.zeros((len(CATEGORIES), dimensions), dtype=np.float32)
    pending = OrderedDict()
    # The evaluator delivers labels. The learner sees only the arriving labels,
    # and keeps at most `capacity` past feature vectors.
    deliveries = schedule_labels(delays)

    count = correct = updated = 0
    by_label = Counter()
    correct_by_label = Counter()
    for tick in range(len(records) + max(delays)):
        for index in deliveries.pop(tick, ()):
            if index not in pending:
                continue
            features = pending.pop(index).astype(np.float32, copy=False)
            date, _, label = records[index]
            logits = weights @ features
            probabilities = np.exp(logits - logits.max())
            probabilities /= probabilities.sum()
            probabilities[label] -= 1
            weights -= 0.5 * np.outer(probabilities, features)
            updated += date >= VALIDATION_START

        if tick >= len(records):
            continue
        date, headline, label = records[tick]
        features = encode(headline)
        prediction = int(np.argmax(weights @ features))
        if date >= VALIDATION_START:
            count += 1
            correct += prediction == label
            by_label[label] += 1
            correct_by_label[label] += prediction == label
        if len(pending) == capacity:
            pending.popitem(last=False)
        pending[tick] = features.astype(dtype, copy=False)

    if count == 0:
        raise ValueError("The replay has no validation events")
    return {
        "buffer_slots": capacity,
        "feature_payload_bytes": capacity * dimensions * np.dtype(dtype).itemsize,
        "validation_examples": count,
        "accuracy": correct / count,
        "macro_recall": sum(correct_by_label[label] / n for label, n in by_label.items()) / len(by_label),
        "labels_used": updated / count,
        "category_counts": {CATEGORIES[label]: n for label, n in sorted(by_label.items())},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", default=20261217, type=int)
    parser.add_argument("--sample-size", default=16000, type=int)
    parser.add_argument("--max-delay", default=512, type=int, help="Delay in arriving events")
    args = parser.parse_args()
    if args.max_delay < 1 or args.sample_size < 1:
        parser.error("--sample-size and --max-delay must be positive")

    config = {
        "seed": args.seed, "sample_size": args.sample_size, "max_delay": args.max_delay,
        "categories": CATEGORIES, "dimensions": DIMENSIONS, "validation_start": VALIDATION_START,
        "learning_rate": 0.5, "majority_window": 512,
        "conditions": {name: {"dtype": np.dtype(dtype).name, "slots": slots} for name, dtype, slots in CONDITIONS},
    }
    with RunArtifacts(args.out, REPO_ROOT, config, dataset=file_fingerprint(args.dataset),
                      entry_point=file_fingerprint(Path(__file__)),
                      model={"identifier": "signed_word_hash_and_online_softmax", "revision": "v1"}) as run:
        records = load_records(args.dataset, args.sample_size, random.Random(args.seed))
        rng = random.Random(args.seed + 1)
        delays = [rng.randint(1, args.max_delay) for _ in records]
        results = {name: replay(records, delays, dtype, slots) for name, dtype, slots in CONDITIONS}
        majority = delayed_majority(records, delays)
        run.write_json("metrics.json", {**results, "delayed_majority": majority})
        lines = [
            "# HuffPost delayed-feedback buffer pilot", "",
            f"Chronological sample: {len(records):,} headlines, {records[0][0]} to {records[-1][0]}.",
            f"Validation headlines from {VALIDATION_START}: {results['fp32_64']['validation_examples']:,}.",
            f"Synthetic uniform label delays of 1 to {args.max_delay} arrivals; seed {args.seed}.",
            "Word hashing and online softmax, identical across conditions.", "",
            "| Feature buffer | Feature payload | Labels used | Accuracy | Macro recall |",
            "|---|---:|---:|---:|---:|",
        ]
        for name, row in results.items():
            lines.append(f"| {name} | {row['feature_payload_bytes'] / 1024:.0f} KiB | "
                         f"{row['labels_used']:.2%} | {row['accuracy']:.2%} | {row['macro_recall']:.2%} |")
        lines.append(f"| Delayed rolling majority | n/a | n/a | "
                     f"{majority['accuracy']:.2%} | {majority['macro_recall']:.2%} |")
        lines += ["", "Feature payload excludes runtime, container overhead and evaluator storage.",
                  "Exploratory single public trace; no encoder, real label delay or latency measurement."]
        run.complete(lines)
        print("\n".join(lines))


if __name__ == "__main__":
    main()
