# Environment

## Where the reported runs were trained

All results in the report and in `results/` were produced on RunPod GPU pods with this image:

| Item | Value |
|---|---|
| Container image | `runpod/pytorch:2.1.0-cu1320-torch280-ubuntu2404` |
| PyTorch | 2.8.0 |
| CUDA | 13.2.0 (host driver must support CUDA 13.2 or later) |
| OS | Ubuntu 24.04 |
| Python | the image's default Python 3 (exact minor version not recorded) |
| Precision | fp32 (no mixed precision or autocast in the training code) |
| Extra packages | installed on top of the image with `pip install -r requirements.txt` |

GPUs used:

| GPU | Memory | Runs |
|---|---|---|
| NVIDIA RTX 4090 | 24 GB | VICReg (10 ep), eigenvalue floor default τ=1 (10 ep), eigenvalue floor final τ=10, w=40 (10 ep); each run alone on the GPU |
| NVIDIA RTX PRO 6000 | 96 GB | SIGReg and no penalty (10 ep), run at the same time on one GPU; the 6 sweep runs (3 ep), 3 at a time |

One training run needs about 13–14 GB of GPU memory, so a 24 GB GPU fits one run at a time. All runs use a single GPU: the repository's multi-GPU code does not work as written.

A 1-epoch VICReg test was also run on an NYU HPC A100 (40 GB) in a Python 3.11 conda environment; it is not part of the reported results.

## Setting up

```bash
git clone https://github.com/rutuja-d-jadhav/jepa-fall26-eigen-floor.git
cd jepa-fall26-eigen-floor
pip install -r requirements.txt
pip install -U "huggingface_hub[cli]"

export SCRATCH=<a folder with ~60 GB free>
export PYTHONPATH=$(pwd)
export THE_WELL_DATA_DIR=$SCRATCH/data
hf download polymathic-ai/active_matter --repo-type dataset --local-dir $THE_WELL_DATA_DIR/active_matter
```

If `USER` is not set (as on RunPod), also run `export USER=root`; the config reads it.

The dataset is about 49 GB (88 files: `train/`, `valid/`, `test/`).

## Running

Training, export and scoring commands are in `README.md` and `RUNS.md`.

Collapse metrics need only numpy and run on a laptop:

```bash
python scripts/collapse_metrics.py results/vicreg_e10.npz results/sigreg_e10.npz \
    results/none_e10.npz results/len_JEPA.npz
```

## Reproducibility notes

- Seed 0 for Python, NumPy and PyTorch (`[seed]` in `physics_jepa/train.py`). cuDNN determinism flags are not set, so reruns match only up to floating-point noise.
- Different runs used different GPU types, and some shared a GPU (see above). Code, config and seed are the same for all runs.
