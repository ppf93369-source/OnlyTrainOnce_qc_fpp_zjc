# Only Train Once (OTO) - Research Fork

This repository is a practical research fork around **Only Train Once (OTO)** for:

- structured pruning and model compression
- CIFAR-10 / SVHN experiments
- robustness evaluation under adversarial attacks (FGSM / BIM / PGD / MIM)

The core package is `only_train_once`, and experiment scripts are under `scripts/`.

## Features

- Graph-based dependency analysis for structured pruning
- HESSO-based structured sparsity optimization interface
- One-shot subnet construction and compressed model export
- Utility scripts for training, pruning, robustness checks, and model size analysis
- GPU smoke-test script for quick environment validation

## Project Layout

```text
only_train_once/       # core pruning/compression package
scripts/               # runnable experiment and utility scripts
configs/               # yaml config examples
data/                  # local datasets (not required for smoke test)
pretrained/            # sample checkpoints
pruned_models/         # generated compressed checkpoints
logger/                # training/evaluation logs
runs/                  # tensorboard logs
```

## Quick Start

### 1) Create a Python 3.11 environment

```powershell
conda create -p .\.conda311 python=3.11 -y
```

### 2) Install GPU PyTorch (example: CUDA 12.8)

```powershell
conda run -p .\.conda311 python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

### 3) Install remaining dependencies

```powershell
conda run -p .\.conda311 python -m pip install -r requirements.txt
```

### 4) Install this package in editable mode

```powershell
conda run -p .\.conda311 python -m pip install -e .
```

### 5) Run GPU smoke test

```powershell
conda run -p .\.conda311 python -B scripts\smoke_gpu.py --run-oto --out-dir .\artifacts\smoke
```

Expected output includes:

- CUDA detected as available
- one training step on GPU
- optional OTO subnet construction success

## Typical Experiment Scripts

- `scripts/check_robust.py`: train/evaluate robustness for CIFAR-10 or SVHN
- `scripts/prune_robust.py`: prune + fine-tune + robustness evaluation
- `scripts/model_size_analyzer.py`: compare model size/params before and after pruning
- `scripts/script_auto_train.py`: run batched experiment parameter sets

## Minimal End-to-End CIFAR-10 Run

1) Train 1 epoch and save a checkpoint:

```powershell
.\.conda311\python.exe -B scripts\check_robust.py --dataset cifar10 --epochs 1 --batch_size 512 --lr 0.1 --milestones 1
```

2) Run pruning + quick fine-tune + robustness evaluation:

```powershell
.\.conda311\python.exe -B scripts\prune_robust.py `
  --model_path pretrained\resnet18_cifar10_train_lr0.1_YYYYMMDD_HHMMSS.pth `
  --dataset cifar-10 `
  --sparsity 0.2 `
  --batch_size 512 `
  --finetune_epochs 1 `
  --max_train_batches 20 `
  --max_test_batches 20 `
  --attack_iterations 2 `
  --prune_dir pruned_models\minimal_e2e
```

Notes:

- `--max_train_batches` / `--max_test_batches` make quick sanity runs practical.
- set those values to `0` for full-dataset evaluation.

## Packaging / Publish Notes

This repo includes:

- `pyproject.toml`
- `setup.py`
- `requirements.txt`
- `MANIFEST.in`
- `LICENSE`

For a clean public release, remove private or large local artifacts before pushing:

- datasets under `data/`
- generated logs under `logger/` and `runs/`
- local checkpoints under `pretrained/` and `pruned_models/`
- local environments (`venv/`, `.conda311/`)

## License

MIT (see [LICENSE](LICENSE)).
