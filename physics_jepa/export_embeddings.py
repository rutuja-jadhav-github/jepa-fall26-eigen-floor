"""[export] Turn a trained encoder into the .npz file that score.py expects.

For every window of every split (stride 1, the same windows as the training loader and score.py),
the frozen encoder sees the window's context frames, and its output (C channels x grid) is pooled
over the grid into one vector per window:
    --pool mean      -> C numbers      (128 for conv_small)
    --pool meanstd   -> 2C numbers     (256 for conv_small; default)
Use the SAME --pool for every method you compare.

Usage (from the repo folder, start-of-session lines already run, on a GPU node):
    python -m physics_jepa.export_embeddings --run_dir $SCRATCH/fall26/runs/vicreg --out exports/vicreg.npz
    python -m physics_jepa.export_embeddings --random --out exports/random.npz          # untrained reference
    python score.py exports/vicreg.npz exports/random.npz                               # val MSE

Quick plumbing test (CPU is fine, but the file will NOT pass score.py because windows are missing):
    python -m physics_jepa.export_embeddings --random --max_files 1 --device cpu --out /tmp/test.npz

Reading each trajectory once and sliding windows over it in memory gives exactly the same inputs as
the training loader (same channel order, same bilinear resize to 224, no noise), but reads ~8x less data.
"""
import argparse
import os
import time
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from .model import get_model_and_loss_cnn
from .utils.hydra import compose

FOLDERS = {"train": "train", "val": "valid", "test": "test"}
FIELD_GROUPS = ("t0_fields", "t1_fields", "t2_fields")  # same order as the training loader


def load_trajectory(f, obj, resolution):
    """All frames of one simulation as a (C, T, H, W) float32 tensor, channels in loader order."""
    parts = []
    for group in FIELD_GROUPS:
        if group not in f:
            continue
        for _, ds in f[group].items():
            if not isinstance(ds, h5py.Dataset):
                continue
            a = ds[obj]                                   # (T, H, W, *components)
            parts.append(a.reshape(a.shape[0], a.shape[1], a.shape[2], -1))
    traj = np.concatenate(parts, axis=-1).astype(np.float32)   # (T, H, W, C)
    t = torch.from_numpy(traj).permute(3, 0, 1, 2).contiguous()  # (C, T, H, W)
    if resolution is not None and tuple(t.shape[-2:]) != (resolution, resolution):
        t = F.interpolate(t, size=(resolution, resolution), mode="bilinear", align_corners=False)
    return t


def pool(emb, how):
    flat = emb.flatten(2).float()                      # (B, C, grid)
    if how == "mean":
        return flat.mean(-1)
    if how == "meanstd":
        return torch.cat([flat.mean(-1), flat.std(-1)], dim=1)
    raise ValueError(how)


@torch.no_grad()
def export_split(encoder, cfg, split, args, device):
    data_dir = Path(os.environ["THE_WELL_DATA_DIR"]) / cfg.dataset.name / "data" / FOLDERS[split]
    paths = sorted([*data_dir.rglob("*.h5"), *data_dir.rglob("*.hdf5")])
    if args.max_files:
        paths = paths[: args.max_files]
    nf = int(cfg.dataset.num_frames)
    X, Y, ids = [], [], []
    for path in paths:
        with h5py.File(path, "r") as f:
            first = f["t0_fields"][next(iter(f["t0_fields"]))]
            n_obj, T = first.shape[:2]
            label = (float(f["scalars"]["alpha"][()]), float(f["scalars"]["zeta"][()]))
            for obj in range(n_obj):
                traj = load_trajectory(f, obj, cfg.dataset.get("resolution", None)).to(device)
                starts = list(range(T - 2 * nf + 1))
                for i in range(0, len(starts), args.batch):
                    ts = starts[i : i + args.batch]
                    batch = torch.stack([traj[:, t : t + nf] for t in ts])  # (B, C, F, H, W): context frames
                    X.append(pool(encoder(batch), args.pool).cpu().numpy())
                    Y.extend([label] * len(ts))
                    ids.extend([f"{path.name}:{obj}:{t}" for t in ts])
                del traj
        print(f"  {split}: {path.name} done ({len(ids)} windows so far)", flush=True)
    return np.concatenate(X).astype(np.float32), np.asarray(Y, dtype=np.float64), np.array(ids, dtype=str)


def diagnostics(Xtr):
    """Collapse checks on the train embeddings: dead dimensions and effective rank (RankMe)."""
    Xc = Xtr - Xtr.mean(0)
    std = Xtr.std(0)
    s = np.linalg.svd(Xc.astype(np.float64), compute_uv=False)
    p = s / (s.sum() + 1e-12)
    rankme = float(np.exp(-(p * np.log(p + 1e-12)).sum()))
    ev = s ** 2
    top1 = float(ev[0] / (ev.sum() + 1e-12))
    print(f"[diagnostics] train X: {Xtr.shape[1]} dims | dims with std < 1e-4: {(std < 1e-4).sum()} | "
          f"median std {np.median(std):.4g} | RankMe {rankme:.1f} | top direction holds {100 * top1:.1f}% of variance")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--run_dir", help="run folder containing last.pt and config.yaml")
    src.add_argument("--random", action="store_true", help="untrained encoder (reference point)")
    ap.add_argument("--encoder_pth", default=None, help="optional: a specific ConvEncoder_<epoch>.pth instead of last.pt")
    ap.add_argument("--config", default="configs/train_activematter_fall26.yaml", help="used with --random")
    ap.add_argument("--out", required=True)
    ap.add_argument("--pool", default="meanstd", choices=["mean", "meanstd"])
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_files", type=int, default=0, help="testing only: limit files per split")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    cfg = OmegaConf.load(Path(args.run_dir) / "config.yaml") if args.run_dir else compose(args.config)
    encoder, _, _ = get_model_and_loss_cnn(
        cfg.model.dims, cfg.model.num_res_blocks, cfg.dataset.num_frames, in_chans=cfg.dataset.num_chans)
    if args.run_dir:
        if args.encoder_pth:
            state = torch.load(args.encoder_pth, map_location="cpu")
            print(f"[export] loaded {args.encoder_pth}")
        else:
            ckpt = torch.load(Path(args.run_dir) / "last.pt", map_location="cpu", weights_only=False)
            state = ckpt["components"][0]
            print(f"[export] loaded encoder from {args.run_dir}/last.pt (epoch index {ckpt['epoch']})")
        encoder.load_state_dict({k.replace("module.", ""): v for k, v in state.items()})
    else:
        print(f"[export] random (untrained) encoder, seed {args.seed}")
    device = torch.device(args.device)
    encoder.eval().to(device)

    out = {"num_frames": np.int64(cfg.dataset.num_frames)}
    t_start = time.time()
    for split in ("train", "val", "test"):
        X, Y, ids = export_split(encoder, cfg, split, args, device)
        out[f"X_{split}"], out[f"y_{split}"], out[f"ids_{split}"] = X, Y, ids
        print(f"[export] {split}: X {X.shape}", flush=True)
    diagnostics(out["X_train"])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **out)
    print(f"[export] saved {args.out} in {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
