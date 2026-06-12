"""
Train the ConformFlow continuous structure autoencoder.

Data format
-----------
Each sample is a single ``.npz`` file under ``--data_dir`` (default
``./data/raw_data``) with:

    struc : (L, 3, 3) float32
        Backbone atoms (N, CA, C) in Ångström.

    seq   : (L,) int64
        Amino-acid indices in 0..19 (X = 20 is reserved for padding).
        Used here only to derive the attention mask for variable-length
        batches — the autoencoder losses are purely geometric and do not
        consume the AA identity.

Variable-length proteins are padded in the collate function.

Outputs
-------
Checkpoints are written to ``--output_dir`` (default
``./model/Latent_{M}/autoencoder``).

Usage
-----
    python train_autoencoder.py                          # uses all defaults
    python train_autoencoder.py --latent_dim 8 --epochs 200
"""

from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger
from pytorch_lightning.strategies import DDPStrategy
from torch.utils.data import DataLoader, Dataset

# Reuses the autoencoder definition (frozen ESM3 trunks + trainable adapters),
# the four geometric Stage-1 reconstruction losses, and the optimizer config.
from conformflow import ConformFlowAutoencoder, PAD_TOKEN


# ──────────────────────────────────────────────────────────────────────────────
# Dataset
# ──────────────────────────────────────────────────────────────────────────────

class StructureDataset(Dataset):
    """One ``.npz`` file per protein with keys ``struc`` and ``seq``.

    Only ``struc`` is used by the loss; ``seq`` is read so that
    variable-length batches can be padded and masked correctly.
    """

    def __init__(self, data_dir: str, max_n_res: int = 512) -> None:
        self.files = sorted(glob.glob(os.path.join(data_dir, "*.npz")))
        if not self.files:
            raise FileNotFoundError(f"No *.npz files under {data_dir}")
        self.max_n_res = max_n_res
        print(f"[data] {len(self.files)} proteins under {data_dir}")

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> dict:
        d = np.load(self.files[idx])
        struc = d["struc"].astype(np.float32)
        seq   = d["seq"].astype(np.int64)
        if struc.ndim != 3 or struc.shape[1:] != (3, 3):
            raise ValueError(
                f"{self.files[idx]}: expected struc shape (L, 3, 3); "
                f"got {struc.shape}"
            )
        if struc.shape[0] != seq.shape[0]:
            raise ValueError(
                f"{self.files[idx]}: struc L={struc.shape[0]} "
                f"!= seq L={seq.shape[0]}"
            )
        if struc.shape[0] > self.max_n_res:
            return self.__getitem__(np.random.randint(0, len(self.files)))
        return {"coords": torch.from_numpy(struc),
                "seq":    torch.from_numpy(seq)}


def collate_padded(batch: list) -> dict:
    """Pad variable-length proteins to the batch's max L."""
    L_max = max(b["seq"].shape[0] for b in batch)
    B = len(batch)
    coords = torch.zeros(B, L_max, 3, 3, dtype=torch.float32)
    seqs   = torch.full((B, L_max), PAD_TOKEN, dtype=torch.long)
    for i, b in enumerate(batch):
        L = b["seq"].shape[0]
        coords[i, :L] = b["coords"]
        seqs[i,   :L] = b["seq"]
    return {"coords": coords, "seq": seqs}


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main(args):
    if not args.output_dir:
        args.output_dir = f"./model/Latent_{args.latent_dim}/autoencoder"
    print(f"[output] checkpoints -> {args.output_dir}")

    model = ConformFlowAutoencoder(
        latent_dim=args.latent_dim,
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
    )

    train_ds = StructureDataset(args.data_dir, max_n_res=args.max_n_res)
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
            filename=f"ae-m{args.latent_dim}-{{epoch}}-{{train_total:.4f}}",
            save_last=True,
        ),
    ]
    logger = CSVLogger("logs", name=f"autoencoder_M{args.latent_dim}")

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
    p.add_argument("--data_dir",     type=str, default="./data/raw_data",
                   help="Directory of *.npz files (each with 'struc' (L, 3, 3) "
                        "and 'seq' (L,) keys). Default: ./data/raw_data.")
    p.add_argument("--output_dir",   type=str, default="",
                   help="Checkpoint dir. Default: ./model/Latent_{M}/autoencoder.")
    p.add_argument("--latent_dim",   type=int, default=4,
                   help="M — continuous latent channel dimension per residue. "
                        "Default: 4.")
    p.add_argument("--batch_size",   type=int, default=8)
    p.add_argument("--max_n_res",    type=int, default=512)
    p.add_argument("--num_workers",  type=int, default=4)
    p.add_argument("--devices",      type=int, default=1)
    p.add_argument("--epochs",       type=int, default=100)
    p.add_argument("--lr",           type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-5)
    p.add_argument("--warmup_steps", type=int,   default=500)
    p.add_argument("--resume_ckpt",  type=str,   default="",
                   help="Path to a .ckpt to resume from (default: start fresh).")
    main(p.parse_args())
