"""
Train the ConformFlow sequence-conditioned latent normalizing flow.

The NF is trained by exact maximum likelihood on per-residue latents
produced by the trained autoencoder.

Two modes
---------
(a) **Encode on the fly** (``--encode``): read raw structures from
    ``--raw_data_dir`` (default ``./data/raw_data``), encode them through
    the trained AE at ``--ae_checkpoint`` (default
    ``./model/Latent_{M}/autoencoder/last.ckpt``), write latent ``.npz``
    files to ``--latent_data_dir`` (default ``./data/latent_data``),
    then train.

(b) **Pre-encoded latents** (default): read latent ``.npz`` files
    directly from ``--latent_data_dir``. The autoencoder is not loaded.

Data formats
------------
Raw data (only used with ``--encode``):

    struc : (L, 3, 3) float32   backbone N/CA/C in Å
    seq   : (L,) int64           AA indices 0..19 (20 = pad)

Latent data:

    latent : (L, M) float32     per-residue continuous latent
    seq    : (L,) int64

Outputs
-------
Checkpoints are written to ``--output_dir`` (default
``./model/Latent_{M}/nf``).

Usage
-----
    # First time: encode raw structures, then train
    python train_nf.py --encode

    # Subsequent runs reuse the latents
    python train_nf.py
"""

from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path

import numpy as np
import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger
from pytorch_lightning.strategies import DDPStrategy
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

# Reuses the dual-stream affine RealNVP architecture, the exact-likelihood
# training loss, and the optimizer config.
from conformflow import ConformFlowLatentNF, PAD_TOKEN


# ──────────────────────────────────────────────────────────────────────────────
# Raw → latent encoding (only used with --encode)
# ──────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def encode_raw_to_latent(raw_dir: str, latent_dir: str, ae_checkpoint: str,
                          device: torch.device) -> None:
    """Encode every ``*.npz`` in ``raw_dir`` through the trained AE and write
    a corresponding ``*.npz`` (keys ``seq`` and ``latent``) under
    ``latent_dir``. One forward pass per protein — small batches keep peak
    memory low across heterogeneous lengths.
    """
    from conformflow import ConformFlowAutoencoder

    print(f"[encode] Loading AE from {ae_checkpoint}")
    ae = ConformFlowAutoencoder.load_from_checkpoint(
        ae_checkpoint, map_location="cpu",
    )
    encoder = ae.model.encoder
    M = int(ae.hparams.latent_dim)
    del ae
    encoder.eval().float().to(device)
    for p in encoder.parameters():
        p.requires_grad = False
    print(f"[encode] AE M = {M}")

    Path(latent_dir).mkdir(parents=True, exist_ok=True)
    raw_files = sorted(glob.glob(os.path.join(raw_dir, "*.npz")))
    if not raw_files:
        raise FileNotFoundError(f"No *.npz files under {raw_dir}")
    print(f"[encode] {len(raw_files)} proteins from {raw_dir} -> {latent_dir}")

    for f in tqdm(raw_files, desc="encode"):
        d = np.load(f)
        struc = d["struc"].astype(np.float32)
        seq   = d["seq"].astype(np.int64)
        if struc.ndim != 3 or struc.shape[1:] != (3, 3):
            print(f"  [skip] {Path(f).name}: bad struc shape {struc.shape}")
            continue
        L = struc.shape[0]
        x = torch.from_numpy(struc[None]).float().to(device)  # (1, L, 3, 3)
        # nm -> Å (in case the user shipped nm)
        if L > 5:
            ca = x[0, :, 1, :]
            mean_bond = float(torch.norm(ca[1:5] - ca[:4], dim=-1).mean())
            if mean_bond < 1.0:
                x = x * 10.0
        attn = torch.ones(1, L, dtype=torch.bool, device=device)
        z, _ = encoder.encode(x, attention_mask=attn)
        latent = z[0].float().cpu().numpy()
        np.savez(Path(latent_dir) / Path(f).name, seq=seq, latent=latent)

    print(f"[encode] done -> {latent_dir}")


# ──────────────────────────────────────────────────────────────────────────────
# Dataset
# ──────────────────────────────────────────────────────────────────────────────

class LatentSeqDataset(Dataset):
    """One ``.npz`` file per sample with keys ``seq`` and ``latent``."""

    def __init__(self, data_dir: str, max_n_res: int = 512) -> None:
        self.files = sorted(glob.glob(os.path.join(data_dir, "*.npz")))
        if not self.files:
            raise FileNotFoundError(f"No *.npz files under {data_dir}")
        self.max_n_res = max_n_res
        print(f"[data] {len(self.files)} samples under {data_dir}")

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> dict:
        d = np.load(self.files[idx])
        seq    = d["seq"].astype(np.int64)
        latent = d["latent"].astype(np.float32)
        if latent.ndim != 2:
            raise ValueError(
                f"{self.files[idx]}: expected latent shape (L, M); got {latent.shape}"
            )
        if seq.shape[0] != latent.shape[0]:
            raise ValueError(
                f"{self.files[idx]}: seq L={seq.shape[0]} "
                f"!= latent L={latent.shape[0]}"
            )
        if seq.shape[0] > self.max_n_res:
            return self.__getitem__(np.random.randint(0, len(self.files)))
        return {"seq":    torch.from_numpy(seq),
                "latent": torch.from_numpy(latent)}


def collate_padded(batch: list) -> dict:
    """Pad variable-length proteins to the batch's max L."""
    L_max = max(b["seq"].shape[0] for b in batch)
    M     = batch[0]["latent"].shape[-1]
    B = len(batch)
    latent = torch.zeros(B, L_max, M, dtype=torch.float32)
    seqs   = torch.full((B, L_max), PAD_TOKEN, dtype=torch.long)
    for i, b in enumerate(batch):
        L = b["seq"].shape[0]
        latent[i, :L] = b["latent"]
        seqs[i,   :L] = b["seq"]
    return {"latent": latent, "seq": seqs}


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main(args):
    # Derive default paths from --latent_dim if the user didn't override.
    if not args.output_dir:
        args.output_dir = f"./model/Latent_{args.latent_dim}/nf"
    if not args.ae_checkpoint:
        args.ae_checkpoint = (
            f"./model/Latent_{args.latent_dim}/autoencoder/last.ckpt"
        )
    print(f"[output] checkpoints -> {args.output_dir}")

    # Optionally encode raw structures -> latents before training.
    if args.encode:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        encode_raw_to_latent(
            raw_dir=args.raw_data_dir,
            latent_dir=args.latent_data_dir,
            ae_checkpoint=args.ae_checkpoint,
            device=device,
        )

    model = ConformFlowLatentNF(
        latent_dim=args.latent_dim,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_big_blocks=args.n_big_blocks,
        n_layers=args.n_layers,
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        n_res=args.max_n_res,
    )

    n_params = sum(p.numel() for p in model.parameters())
    n_train  = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[model] params: total {n_params:,}, trainable {n_train:,}, "
          f"latent_dim M = {args.latent_dim}")

    train_ds = LatentSeqDataset(args.latent_data_dir, max_n_res=args.max_n_res)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collate_padded,
        drop_last=True,
        persistent_workers=args.num_workers > 0,
    )

    callbacks = [
        ModelCheckpoint(
            dirpath=args.output_dir,
            monitor="train/total", mode="min", save_top_k=3,
            filename=f"nf-m{args.latent_dim}-{{epoch}}-{{train_total:.4f}}",
            save_last=True,
        ),
    ]
    logger = CSVLogger("logs", name=f"nf_M{args.latent_dim}")

    use_gpu = torch.cuda.is_available()
    trainer = pl.Trainer(
        max_epochs=args.epochs,
        accelerator="gpu" if use_gpu else "cpu",
        devices=args.devices if use_gpu else 1,
        strategy=(DDPStrategy(find_unused_parameters=True)
                  if (use_gpu and args.devices > 1) else "auto"),
        gradient_clip_val=1.0,
        log_every_n_steps=10,
        callbacks=callbacks,
        logger=logger,
        precision="bf16-mixed" if use_gpu else 32,
    )

    trainer.fit(model, train_loader, ckpt_path=args.resume_ckpt or None)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--latent_data_dir", type=str, default="./data/latent_data",
                   help="Directory of *.npz files with 'seq' (L,) and "
                        "'latent' (L, M) keys. Default: ./data/latent_data.")
    p.add_argument("--raw_data_dir",    type=str, default="./data/raw_data",
                   help="Directory of *.npz files with 'seq' (L,) and "
                        "'struc' (L, 3, 3) keys. Used only with --encode.")
    p.add_argument("--encode", action="store_true",
                   help="Before training, encode every protein in "
                        "--raw_data_dir through the trained AE at "
                        "--ae_checkpoint and write latent .npz files into "
                        "--latent_data_dir. Skip on subsequent runs.")
    p.add_argument("--ae_checkpoint", type=str, default="",
                   help="AE checkpoint used for --encode. Default: "
                        "./model/Latent_{M}/autoencoder/last.ckpt.")
    p.add_argument("--output_dir",   type=str, default="",
                   help="Checkpoint dir. Default: ./model/Latent_{M}/nf.")
    p.add_argument("--latent_dim",   type=int, default=4,
                   help="M — continuous latent channel dimension per residue. "
                        "Must match the M of the AE used for encoding. "
                        "Default: 4.")
    p.add_argument("--batch_size",   type=int, default=64)
    p.add_argument("--max_n_res",    type=int, default=512)
    p.add_argument("--num_workers",  type=int, default=4)
    p.add_argument("--devices",      type=int, default=1)
    p.add_argument("--epochs",       type=int, default=1000)
    # Flow architecture (same defaults as ConformFlow)
    p.add_argument("--d_model",      type=int, default=256)
    p.add_argument("--n_heads",      type=int, default=8)
    p.add_argument("--n_big_blocks", type=int, default=12)
    p.add_argument("--n_layers",     type=int, default=4)
    # Optimiser
    p.add_argument("--lr",           type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-5)
    p.add_argument("--warmup_steps", type=int,   default=500)
    p.add_argument("--resume_ckpt",  type=str,   default="",
                   help="Path to a .ckpt to resume from (default: start fresh).")
    main(p.parse_args())
