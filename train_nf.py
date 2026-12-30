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
# Dataset
# ──────────────────────────────────────────────────────────────────────────────

class ProteinEnsembleDataset(Dataset):

    def __init__(self, data_dir: str, max_n_res: int = 512):

        self.samples = []
        self.max_n_res = max_n_res

        self.k_templates = 5
        self.stage = 1
        self.n_repeats = 4
        # Iterate over protein directories.
        for protein_id in sorted(os.listdir(data_dir)):

            protein_dir = os.path.join(data_dir, protein_id)

            if not os.path.isdir(protein_dir):
                continue

            # Check protein length.
            topology_path = os.path.join(protein_dir, "topology.npz")

            with np.load(topology_path) as topology:
                n_res = len(topology["seq"])

            if n_res > self.max_n_res:
                continue

            # Iterate over the three MD replicas.
            for replica_id in range(1, 4):

                traj_path = os.path.join(
                    protein_dir, f"replica_{replica_id}.npy"
                )

                # Read trajectory shape without loading all frames.
                trajectory = np.load(traj_path, mmap_mode="r")

                n_frames = trajectory.shape[0]

                # Each MD frame is one training sample.
                for frame_id in range(n_frames):
                
                    for repeat_id in range(self.n_repeats):
                
                        self.samples.append(
                            (protein_dir, replica_id, frame_id, repeat_id)
                        )

        if not self.samples:
            raise ValueError(f"No training samples found in {data_dir}")

        print(f"[data] {len(self.samples)} training samples")

    def __len__(self):
        return len(self.samples)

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
    print(f"[output] checkpoints -> {args.output_dir}")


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
