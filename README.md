# AMD ROCm Inference Benchmark

A lightweight tool for benchmarking AI model inference performance on **AMD GPUs** using PyTorch with ROCm support.

## Features

- 🚀 Benchmark text generation models (GPT-2, LLaMA, Mistral, etc.)
- 📊 Benchmark embedding models (sentence-transformers, BERT, etc.)
- 🎯 Auto-detect AMD ROCm / CUDA devices
- 📈 Measure latency, throughput, VRAM usage
- 💾 Export results to JSON for comparison
- 🔧 Support for float16, float32, bfloat16 precision

## Quick Start

```bash
pip install torch transformers
python bench.py --model gpt2 --task generate --runs 10
```

## Usage

```bash
# Check device info
python bench.py --info

# Benchmark GPT-2 text generation
python bench.py --model gpt2 --task generate --batch-size 4 --seq-len 256

# Benchmark sentence embeddings
python bench.py --model sentence-transformers/all-MiniLM-L6-v2 --task embed

# Save results to JSON
python bench.py --model gpt2 --output results/gpt2_benchmark.json

# Force specific device
python bench.py --model gpt2 --device cuda:0 --dtype float16
```

## Requirements

- Python 3.9+
- PyTorch with ROCm (for AMD GPUs) or CUDA (for NVIDIA GPUs)
- Transformers (HuggingFace)

### AMD GPU Setup

```bash
# Install PyTorch with ROCm 6.x
pip install torch --index-url https://download.pytorch.org/whl/rocm6.2

# Install transformers
pip install transformers
```

## Benchmark Results

Results include:
- **Latency** — average inference time (ms)
- **Throughput** — tokens per second (for generation tasks)
- **VRAM Usage** — GPU memory allocated and peak usage

## Example Output

```
============================================================
  Model:      gpt2
  Device:     cuda:0
  Dtype:      float16
  Batch:      4
  Seq Length: 256
  Latency:    142.35 ms
  Throughput: 1798.42 tokens/sec
  VRAM Used:  512 MB
  VRAM Peak:  1024 MB
============================================================
```

## License

MIT
