"""CPU MiniLM compression screen with the HuffPost delayed-feedback protocol."""

import argparse
import io
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from buffer_pilot import CATEGORIES, REPO_ROOT, VALIDATION_START, delayed_majority, load_records, replay
from llm_pruning.run_artifacts import RunArtifacts, file_fingerprint


@torch.inference_mode()
def embed(model, tokenizer, text):
    inputs = tokenizer(text, truncation=True, max_length=64, return_tensors="pt")
    hidden = model(**inputs).last_hidden_state
    return torch.nn.functional.normalize(hidden.mean(dim=1))[0].numpy()


def assess(model, tokenizer, records, delays):
    for _, text, _ in records[:20]:
        embed(model, tokenizer, text)
    elapsed_ms = []

    def encode(text):
        start = perf_counter()
        vector = embed(model, tokenizer, text)
        elapsed_ms.append(1000 * (perf_counter() - start))
        return vector

    result = replay(records, delays, np.float32, 128, encode=encode, dimensions=model.config.hidden_size)
    with io.BytesIO() as output:
        torch.save(model.state_dict(), output)
        result["serialized_encoder_bytes"] = output.tell()
    result["encode_median_ms"] = float(np.median(elapsed_ms))
    result["encode_p95_ms"] = float(np.quantile(elapsed_ms, 0.95))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--encoder", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--sample-size", default=6000, type=int)
    parser.add_argument("--seed", default=20261217, type=int)
    args = parser.parse_args()
    if args.sample_size < 1:
        parser.error("--sample-size must be positive")

    torch.set_num_threads(1)
    torch.backends.quantized.engine = "x86"
    config = {
        "sample_size": args.sample_size, "seed": args.seed, "max_delay": 512,
        "categories": CATEGORIES, "validation_start": VALIDATION_START,
        "learning_rate": 0.5, "buffer_slots": 128, "buffer_dtype": "float32",
        "max_tokens": 64, "warmup_calls_per_model": 20, "cpu_threads": 1,
        "quantized_engine": torch.backends.quantized.engine,
    }
    model_info = {
        "identifier": "sentence-transformers/all-MiniLM-L6-v2",
        "revision": "c9745ed1d9f207416be6d2e6f8de32d1f16199bf",
        "local_files": [file_fingerprint(args.encoder / name) for name in (
            "config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"
        )],
    }
    with RunArtifacts(args.out, REPO_ROOT, config, model=model_info,
                      dataset=file_fingerprint(args.dataset),
                      code=[file_fingerprint(Path(__file__)), file_fingerprint(Path(__file__).with_name("buffer_pilot.py"))]) as run:
        records = load_records(args.dataset, args.sample_size, random.Random(args.seed))
        rng = random.Random(args.seed + 1)
        delays = [rng.randint(1, config["max_delay"]) for _ in records]
        tokenizer = AutoTokenizer.from_pretrained(args.encoder, local_files_only=True)
        encoder = AutoModel.from_pretrained(args.encoder, local_files_only=True).eval()
        results = {"MiniLM FP32": assess(encoder, tokenizer, records, delays)}
        torch.ao.quantization.quantize_dynamic(encoder, {torch.nn.Linear}, dtype=torch.qint8, inplace=True)
        results["MiniLM dynamic INT8 Linear"] = assess(encoder, tokenizer, records, delays)
        results["Word hashing"] = replay(records, delays, np.float32, 128)
        results["Delayed rolling majority"] = delayed_majority(records, delays)
        run.write_json("metrics.json", results)

        lines = [
            "# HuffPost CPU encoder screen", "",
            f"Chronological sample: {len(records):,} headlines; validation: "
            f"{results['MiniLM FP32']['validation_examples']:,} from {VALIDATION_START}.",
            "Synthetic label delay and identical 128-slot FP32 feature buffers for the learned classifiers.",
            "Single CPU thread, one headline per encoder call.", "",
            "| Features | Accuracy | Macro recall | Serialized encoder | Encode median / p95 |",
            "|---|---:|---:|---:|---:|",
        ]
        for name, row in results.items():
            if "serialized_encoder_bytes" in row:
                storage = f"{row['serialized_encoder_bytes'] / 2**20:.1f} MiB"
                latency = f"{row['encode_median_ms']:.2f} / {row['encode_p95_ms']:.2f} ms"
            else:
                storage = latency = "n/a"
            lines.append(f"| {name} | {row['accuracy']:.2%} | {row['macro_recall']:.2%} | {storage} | {latency} |")
        lines += ["", "Encoder latency includes tokenization and pooling. No arrival queue or deadline was simulated.",
                  "Serialized sizes are state dictionaries, distinct from resident or peak memory."]
        run.complete(lines)
        print("\n".join(lines))


if __name__ == "__main__":
    main()
