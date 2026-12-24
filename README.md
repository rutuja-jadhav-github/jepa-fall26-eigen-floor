# Eigenvalue floor: preventing representation collapse in a JEPA on `active_matter`

Team **len_JEPA**, NYU Deep Learning (Fall 2026) final project.

Link to our presentation:

[![Link to our presentation](jepathumbnail.png)](https://youtu.be/akYMLoMazFk)

## Context

This repository is derived from the official code repository for the paper
[Representation Learning for Spatiotemporal Physical Systems](https://arxiv.org/abs/2603.13227):
https://github.com/helenqu/physical-representation-learning

Everything here (model, data loading, training loop, VICReg and SIGReg losses) comes from that codebase. Our changes are listed below.

**Data:** the `active_matter` dataset from The Well, hosted on Hugging Face:
https://huggingface.co/datasets/polymathic-ai/active_matter

**Evaluation:** `score.py` is the course's scoring script, unchanged.

## Our Contribution

A JEPA learns by predicting the embedding of future frames from the embedding of past frames. Left alone, it can "collapse": the encoder outputs nearly the same thing for every input, which makes the prediction trivially easy but useless. An anti-collapse term in the loss prevents this.

We compared four anti-collapse choices, all with the course's encoder and config, trained from scratch for 10 epochs with seed 0:

| Name | Loss |
|---|---|
| `vicreg` | 2·MSE + 40·spread + 2·covariance (repo default) |
| `sigreg` | 2·MSE + 1·SIGReg |
| `none` | 2·MSE only (no anti-collapse term) |
| `eigfloor_f<floor>_c<weight>` (ours) | 2·MSE + weight · mean over k of max(0, floor − λ_k) |

**Our criterion, the eigenvalue floor:** take the embeddings in a batch, compute their 128×128 covariance matrix, and find its eigenvalues λ_k (how much the embeddings spread in each direction). Any direction whose spread falls below the floor is penalised. It is applied to both the predictions and the targets, and the two penalties are averaged. So no direction can shrink towards zero without a cost.

**Choosing the settings:** floor ∈ {1, 10, 40} × weight ∈ {4, 40}, 3 epochs each, chosen by validation score. Selected: **floor 10, weight 40**, then trained for 10 epochs like the baselines.

## Results (test split, 10 epochs)

Scores are MSE on z-scored α and ζ from `score.py` (lower is better). Average = mean of linear and kNN.

| Method | Linear | kNN | Average |
|---|---|---|---|
| VICReg | 0.1874 | 0.2125 | 0.1999 |
| SIGReg | 0.1764 | 0.2039 | 0.1902 |
| No penalty | 0.2005 | 0.1944 | 0.1975 |
| **Eigenvalue floor (floor 10, weight 40)** | 0.1799 | 0.1922 | **0.1861** |

Collapse check on the test embeddings (256 numbers per window):

| Method | Numbers that barely vary (std < 1e-4) | Median std |
|---|---|---|
| VICReg | 0 | 0.106 |
| SIGReg | 255 | 0.000038 |
| No penalty | 256 | 0.000019 |
| **Eigenvalue floor** | 0 | 0.465 |

In short: all four methods score similarly on the probes (the differences are smaller than the change between validation and test). But SIGReg and no penalty have collapsed in size, while the eigenvalue floor keeps every number alive with the largest spread. The probes do not show this because `score.py` rescales every feature before fitting.

Full scores (α and ζ separately, validation and test, the sweep) are in `results/`.

## What we changed in the original code

- `physics_jepa/train.py`: resume from the last finished epoch, fixed seed, a switch to choose the anti-collapse method (`model.loss`), final epoch always saved. The original file is kept as `physics_jepa/train_orig.py`.
- `physics_jepa/model.py`: added `eig_floor_loss` (marked `[eigfloor]`). VICReg and SIGReg are unchanged.
- New: `physics_jepa/export_embeddings.py` (frozen encoder → embeddings in `score.py` format), `scripts/run.sh` (one script for every method), `RUNS.md` (step-by-step guide), `score.py` (course).

## How to run

**Setup** (one GPU; a run needs about 13–14 GB of GPU memory):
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
If `USER` is not set on your machine (e.g. RunPod), also run `export USER=root`.

**Train** (10 epochs by default; set `EPOCHS=3` for the sweep):
```bash
bash scripts/run.sh vicreg
bash scripts/run.sh sigreg
bash scripts/run.sh none
bash scripts/run.sh eigfloor_f10_c40
```
Runs go to `$SCRATCH/fall26/runs/<method>_e<epochs>`, logs to `logs/<method>_e<epochs>.out`. Running the same command again resumes an unfinished run. Run one method per GPU at a time.

**Export embeddings and score:**
```bash
python -m physics_jepa.export_embeddings --run_dir $SCRATCH/fall26/runs/eigfloor_f10_c40_e10 --out exports/eigfloor_f10_c40_e10.npz
python score.py exports/eigfloor_f10_c40_e10.npz          # validation
python score.py --test exports/eigfloor_f10_c40_e10.npz   # test (once, at the end)
```

More detail: `RUNS.md`.

## What's in `results/`

- One folder per run (`vicreg_e10`, `sigreg_e10`, `none_e10`, `eigfloor_f1_c40_e10`, `eigfloor_f10_c40_e10`, and the six 3-epoch sweep runs): trained encoder weights (`ConvEncoder_*.pth`), `config.yaml`, `train.log`.
- `<run>.npz`: exported embeddings for each run.
- `len_JEPA.npz`: our submission (the final eigenvalue-floor model).
- `val_scores_*.txt`, `test_scores.txt`, `test_receipts.txt`: score outputs.
- `wandb_pod1.tgz`, `wandb_pod2.tgz`: offline Weights & Biases logs.

## Known limitations

- One seed per method; differences between methods on test are small relative to the validation-to-test change.
- For the eigenvalue floor, 3-epoch runs scored better than 10-epoch runs on validation; we did not test whether the baselines behave the same way.
- The original repo's multi-GPU code does not work as written; all runs used a single GPU.
