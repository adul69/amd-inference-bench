#!/usr/bin/env python3
"""
Run benchmarks across multiple models and save results.
Usage: python examples/run_all.py
"""

import subprocess
import sys
from pathlib import Path

MODELS = [
    ("gpt2", "generate", 1, 128),
    ("gpt2-medium", "generate", 1, 128),
    ("sentence-transformers/all-MiniLM-L6-v2", "embed", 8, 256),
]

RESULTS_DIR = Path(__file__).parent.parent / "results"


def run_benchmark(model, task, batch_size, seq_len):
    output = RESULTS_DIR / f"{model.replace('/', '_')}_{task}.json"
    cmd = [
        sys.executable, "bench.py",
        "--model", model,
        "--task", task,
        "--batch-size", str(batch_size),
        "--seq-len", str(seq_len),
        "--output", str(output),
    ]
    print(f"\n>>> Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    for model, task, batch_size, seq_len in MODELS:
        try:
            run_benchmark(model, task, batch_size, seq_len)
        except subprocess.CalledProcessError as e:
            print(f"FAILED: {model} — {e}")

    print(f"\n✅ All results saved to {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
