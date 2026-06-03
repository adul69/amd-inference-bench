#!/usr/bin/env python3
"""
AMD ROCm Inference Benchmark Tool
Benchmarks popular AI models on AMD GPUs using PyTorch + ROCm.
Supports: text generation, image classification, embeddings.
"""

import argparse
import json
import time
import sys
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional

import torch


@dataclass
class BenchmarkResult:
    model_name: str
    device: str
    dtype: str
    batch_size: int
    seq_len: Optional[int]
    latency_ms: float
    throughput_tokens_per_sec: Optional[float]
    memory_used_mb: float
    memory_peak_mb: float


def get_device_info() -> dict:
    """Collect GPU/device information."""
    info = {
        "pytorch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "rocm_available": hasattr(torch.version, "hip") and torch.version.hip is not None,
    }
    if torch.cuda.is_available():
        info["gpu_name"] = torch.cuda.get_device_name(0)
        info["gpu_memory_mb"] = torch.cuda.get_device_properties(0).total_mem / 1024 / 1024
        info["gpu_count"] = torch.cuda.device_count()
        if hasattr(torch.version, "hip"):
            info["hip_version"] = torch.version.hip
    return info


def benchmark_text_generation(model_name: str, device: str, dtype: str, batch_size: int, seq_len: int, warmup: int = 3, runs: int = 10) -> BenchmarkResult:
    """Benchmark text generation (decoder) models."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch_dtype = getattr(torch, dtype)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch_dtype, low_cpu_mem_usage=True
    ).to(device)
    model.eval()

    # Prepare input
    dummy_text = "The future of AI on AMD GPUs is"
    inputs = tokenizer([dummy_text] * batch_size, return_tensors="pt", padding=True, max_length=seq_len, truncation=True).to(device)

    # Warmup
    with torch.no_grad():
        for _ in range(warmup):
            model.generate(**inputs, max_new_tokens=1, do_sample=False)

    if device.startswith("cuda"):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    # Benchmark generate
    latencies = []
    generated_tokens = []
    with torch.no_grad():
        for _ in range(runs):
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            start = time.perf_counter()
            output = model.generate(**inputs, max_new_tokens=64, do_sample=False)
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            elapsed = (time.perf_counter() - start) * 1000
            latencies.append(elapsed)
            generated_tokens.append(output.shape[-1] - inputs["input_ids"].shape[-1])

    avg_latency = sum(latencies) / len(latencies)
    avg_tokens = sum(generated_tokens) / len(generated_tokens)
    throughput = (avg_tokens / (avg_latency / 1000)) * batch_size if avg_latency > 0 else 0

    mem_used = torch.cuda.memory_allocated() / 1024 / 1024 if device.startswith("cuda") else 0
    mem_peak = torch.cuda.max_memory_allocated() / 1024 / 1024 if device.startswith("cuda") else 0

    return BenchmarkResult(
        model_name=model_name,
        device=device,
        dtype=dtype,
        batch_size=batch_size,
        seq_len=seq_len,
        latency_ms=round(avg_latency, 2),
        throughput_tokens_per_sec=round(throughput, 2),
        memory_used_mb=round(mem_used, 2),
        memory_peak_mb=round(mem_peak, 2),
    )


def benchmark_embedding(model_name: str, device: str, dtype: str, batch_size: int, seq_len: int, warmup: int = 3, runs: int = 10) -> BenchmarkResult:
    """Benchmark sentence embedding models."""
    from transformers import AutoModel, AutoTokenizer

    torch_dtype = getattr(torch, dtype)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name, torch_dtype=torch_dtype).to(device)
    model.eval()

    dummy_text = "Benchmarking AMD ROCm inference performance"
    inputs = tokenizer([dummy_text] * batch_size, return_tensors="pt", padding=True, max_length=seq_len, truncation=True).to(device)

    # Warmup
    with torch.no_grad():
        for _ in range(warmup):
            model(**inputs)

    if device.startswith("cuda"):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    latencies = []
    with torch.no_grad():
        for _ in range(runs):
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            start = time.perf_counter()
            model(**inputs)
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            latencies.append((time.perf_counter() - start) * 1000)

    avg_latency = sum(latencies) / len(latencies)
    mem_used = torch.cuda.memory_allocated() / 1024 / 1024 if device.startswith("cuda") else 0
    mem_peak = torch.cuda.max_memory_allocated() / 1024 / 1024 if device.startswith("cuda") else 0

    return BenchmarkResult(
        model_name=model_name,
        device=device,
        dtype=dtype,
        batch_size=batch_size,
        seq_len=seq_len,
        latency_ms=round(avg_latency, 2),
        throughput_tokens_per_sec=None,
        memory_used_mb=round(mem_used, 2),
        memory_peak_mb=round(mem_peak, 2),
    )


def print_result(result: BenchmarkResult):
    """Pretty-print benchmark result."""
    print(f"\n{'='*60}")
    print(f"  Model:      {result.model_name}")
    print(f"  Device:     {result.device}")
    print(f"  Dtype:      {result.dtype}")
    print(f"  Batch:      {result.batch_size}")
    if result.seq_len:
        print(f"  Seq Length: {result.seq_len}")
    print(f"  Latency:    {result.latency_ms:.2f} ms")
    if result.throughput_tokens_per_sec:
        print(f"  Throughput: {result.throughput_tokens_per_sec:.2f} tokens/sec")
    print(f"  VRAM Used:  {result.memory_used_mb:.0f} MB")
    print(f"  VRAM Peak:  {result.memory_peak_mb:.0f} MB")
    print(f"{'='*60}")


def main():
    parser = argparse.ArgumentParser(description="AMD ROCm Inference Benchmark")
    parser.add_argument("--model", type=str, default="gpt2", help="HuggingFace model name")
    parser.add_argument("--task", type=str, choices=["generate", "embed"], default="generate", help="Task type")
    parser.add_argument("--device", type=str, default=None, help="Device (auto-detect if not set)")
    parser.add_argument("--dtype", type=str, default="float16", choices=["float16", "float32", "bfloat16"])
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--output", type=str, default=None, help="Save results to JSON file")
    parser.add_argument("--info", action="store_true", help="Print device info and exit")
    args = parser.parse_args()

    # Device setup
    if args.device is None:
        if torch.cuda.is_available():
            args.device = "cuda:0"
        else:
            args.device = "cpu"
            print("WARNING: No GPU detected, running on CPU", file=sys.stderr)

    if args.info:
        info = get_device_info()
        print(json.dumps(info, indent=2))
        return

    print(f"AMD ROCm Inference Benchmark")
    print(f"Device: {args.device}")

    if args.task == "generate":
        result = benchmark_text_generation(args.model, args.device, args.dtype, args.batch_size, args.seq_len, args.warmup, args.runs)
    else:
        result = benchmark_embedding(args.model, args.device, args.dtype, args.batch_size, args.seq_len, args.warmup, args.runs)

    print_result(result)

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(asdict(result), f, indent=2)
        print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
