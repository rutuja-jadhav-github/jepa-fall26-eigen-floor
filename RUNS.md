# Fall 2026 runs: how to train, export and score

## Every session
```bash
source $SCRATCH/miniforge3/bin/activate
conda activate $SCRATCH/envs/jepa
export HF_HOME=$SCRATCH/hf_cache
export PIP_CACHE_DIR=$SCRATCH/pip_cache
export PYTHONPATH=$SCRATCH/physical-representation-learning
export THE_WELL_DATA_DIR=$SCRATCH/data
cd $SCRATCH/physical-representation-learning
```

## Methods
All use `configs/train_activematter_fall26.yaml` and **seed 0**; **10 epochs** unless `EPOCHS=...` is given. Only the anti-collapse term differs.

| Name | Loss |
|---|---|
| `vicreg` | 2·MSE + 40·spread + 2·covariance (repo default) |
| `sigreg` | 2·MSE + 1·SIGReg |
| `none` | 2·MSE only, expected to collapse |
| `eigfloor_f<floor>_c<weight>` | 2·MSE + weight·mean(max(0, floor − eigenvalue)) over the covariance eigenvalues |

## Train (in a GPU session)
```bash
bash scripts/run.sh vicreg sigreg none                # baselines, 10 epochs
EPOCHS=3 bash scripts/run.sh eigfloor_f1_c4 eigfloor_f10_c4 eigfloor_f40_c4      # sweep, part 1
EPOCHS=3 bash scripts/run.sh eigfloor_f1_c40 eigfloor_f10_c40 eigfloor_f40_c40   # sweep, part 2
bash scripts/run.sh eigfloor_f<best>_c<best>          # final run, 10 epochs
```
- Run folder: `$SCRATCH/fall26/runs/<method>_e<epochs>` (`last.pt`, `ConvEncoder_<epoch>.pth`, `config.yaml`). Log: `logs/<method>_e<epochs>.out`.
- **Sweep:** floor ∈ {1, 10, 40} × weight ∈ {4, 40}, 3 epochs each, chosen by `score.py` validation MSE (not by training loss). The final run starts fresh at 10 epochs.
- **Resume:** run the same command again in a new session; it continues after the last finished epoch.
- **Never start the same method twice at the same time** (both would write to the same folder). Check with `ps -u $USER | grep python`.
- **Teammates in parallel:** each person runs different methods in their own `$SCRATCH`. Agree who runs what.

Progress: `grep "\[resume\]" logs/*.out` (one line per finished epoch).

Quick smoke test of a new method (a few minutes, separate folder):
```bash
python -m physics_jepa.train_jepa configs/train_activematter_fall26.yaml train.num_epochs=1 +train.steps=50 \
  +train.run_dir=$SCRATCH/fall26/runs/smoke_eigfloor +model.loss=eig_floor --dry_run
```

## Export embeddings (GPU) and score (CPU is fine)
```bash
python -m physics_jepa.export_embeddings --run_dir $SCRATCH/fall26/runs/vicreg_e10 --out exports/vicreg_e10.npz
python -m physics_jepa.export_embeddings --random --out exports/random.npz      # untrained reference
python score.py exports/*.npz                                                  # validation MSE
```
- Same `--pool` (default `meanstd`, 256 numbers per window) for every method.
- The exporter also prints collapse diagnostics: dead dimensions, RankMe, share of the top direction.
- `python score.py --test ...` **only once, at the very end**.

## Changes to the original repo (for the report's diff: `git diff upstream/main`)
- `physics_jepa/train.py`: resume (`[resume]`), fixed seed (`[seed]`), method switch (`[methods]`), final epoch always saved.
- `physics_jepa/model.py`: `eig_floor_loss` (`[eigfloor]`); VICReg and SIGReg unchanged.
- New: `physics_jepa/export_embeddings.py`, `scripts/run.sh`, `RUNS.md`.
