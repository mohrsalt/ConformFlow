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

        # Shared across DataLoader workers.
        self.epoch = torch.tensor(0).share_memory_()
        self.stage = torch.tensor(1).share_memory_()

        for protein_id in sorted(os.listdir(data_dir)):

            protein_dir = os.path.join(data_dir, protein_id)

            if not os.path.isdir(protein_dir):
                continue

            topology_path = os.path.join(protein_dir, "topology.npz")

            with np.load(topology_path) as topology:
                n_res = len(topology["seq"])

            if n_res > self.max_n_res:
                continue

            for replica_id in range(1, 4):

                traj_path = os.path.join(
                    protein_dir, f"replica_{replica_id}.npy"
                )

                trajectory = np.load(traj_path, mmap_mode="r")

                n_frames = trajectory.shape[0]

                # Each MD frame appears exactly once.
                for frame_id in range(n_frames):

                    self.samples.append(
                        (protein_dir, replica_id, frame_id)
                    )

        if not self.samples:
            raise ValueError(f"No training samples found in {data_dir}")

        print(f"[data] {len(self.samples)} training samples")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
    
        protein_dir, replica_id, frame_id = self.samples[idx]
    
        epoch = self.epoch.item()
        stage = self.stage.item()
    
        # 1. Load sequence and atom validity mask.
        with np.load(os.path.join(protein_dir, "topology.npz")) as topology:
    
            seq = torch.tensor(topology["seq"], dtype=torch.long)
    
            atom_mask = torch.tensor(
                topology["atom_mask"], dtype=torch.bool
            )
    
        # 2. Load target MD frame.
        trajectory = np.load(
            os.path.join(protein_dir, f"replica_{replica_id}.npy"),
            mmap_mode="r",
        )
    
        coords = torch.tensor(
            trajectory[frame_id], dtype=torch.float32
        )
    
        # 3. Load cached ESM-2 embeddings.
        esm2 = torch.load(
            os.path.join(protein_dir, "esm2.pt"),
            map_location="cpu",
            weights_only=True,
        )
    
        # 4. Load cached MHT embeddings.
        mht_data = torch.load(
            os.path.join(protein_dir, "mht.pt"),
            map_location="cpu",
            weights_only=True,
        )
    
        mht = mht_data["atom_embeddings"]
    
        # 5. Select template source.
        if stage == 1:
            use_md = True
    
        elif stage == 2:
            use_md = (idx + epoch) % 2 == 0
    
        elif stage == 3:
            use_md = False
    
        else:
            raise ValueError("Training stage must be 1, 2 or 3")
    
        # 6. Retrieve predetermined MD templates.
        if use_md:
    
            template_indices = np.load(
                os.path.join(protein_dir, "template_indices.npy"),
                mmap_mode="r",
            )
    
            n_repeats = template_indices.shape[2]
    
            # Cycle through precomputed template sets.
            if stage == 1:
                repeat_id = epoch % n_repeats
            else:
                repeat_id = (epoch // 2) % n_repeats
    
            # Shape [K,2]
            selected = template_indices[
                replica_id - 1, frame_id, repeat_id
            ]
    
            replica_embeddings = {}
    
            for r in np.unique(selected[:, 0]):
    
                if r == replica_id - 1:
                    raise ValueError("Template from target replica")
    
                replica_embeddings[r] = torch.load(
                    os.path.join(
                        protein_dir,
                        "protformer_md",
                        f"replica_{r + 1}.pt",
                    ),
                    map_location="cpu",
                    weights_only=True,
                    mmap=True,
                )
    
            templates = torch.stack([
                replica_embeddings[r][f]
                for r, f in selected
            ])
    
        # 7. Otherwise use AF2 templates.
        else:
    
            templates = torch.load(
                os.path.join(
                    protein_dir, "protformer_af2", "templates.pt"
                ),
                map_location="cpu",
                weights_only=True,
            )
    
        if len(templates) != self.k_templates:
            raise ValueError("Incorrect number of templates")
    
        return {
            "seq": seq,                 # [L]
            "coords": coords,           # [L,37,3]
            "atom_mask": atom_mask,     # [L,37]
            "esm2": esm2,               # [L,1280]
            "mht": mht,                 # [L,37,512]
            "templates": templates,     # [K,L,640]
        }


def collate_padded(batch: list) -> dict:
    """Pad variable-length proteins to the longest protein in the batch."""

    B = len(batch)
    L_max = max(b["seq"].shape[0] for b in batch)
    K = batch[0]["templates"].shape[0]

    # Initialise padded tensors.
    seq = torch.full((B, L_max), PAD_TOKEN, dtype=torch.long)

    coords = torch.zeros(B, L_max, 37, 3)
    atom_mask = torch.zeros(B, L_max, 37, dtype=torch.bool)
    residue_mask = torch.zeros(B, L_max, dtype=torch.bool)

    esm2 = torch.zeros(B, L_max, 1280)
    mht = torch.zeros(B, L_max, 37, 512)
    templates = torch.zeros(B, K, L_max, 640)

    # Fill valid positions for each protein.
    for i, b in enumerate(batch):

        L = b["seq"].shape[0]

        seq[i, :L] = b["seq"]
        coords[i, :L] = b["coords"]
        atom_mask[i, :L] = b["atom_mask"]
        residue_mask[i, :L] = True

        esm2[i, :L] = b["esm2"]
        mht[i, :L] = b["mht"]
        templates[i, :, :L] = b["templates"]

    return {
        "seq": seq,
        "coords": coords,
        "atom_mask": atom_mask,
        "residue_mask": residue_mask,
        "esm2": esm2,
        "mht": mht,
        "templates": templates,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main(args):

    # pl.seed_everything(args.seed, workers=True)

    # 1. Initialise model
    model = ConformFlowLatentNF(
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_big_blocks=args.n_big_blocks,
        n_layers=args.n_layers,
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
    )

    n_params = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"[model] Total parameters: {n_params:,}")
    print(f"[model] Trainable parameters: {n_train:,}")

    # 2. Initialise training dataset
    train_ds = ProteinEnsembleDataset(
        args.train_data_dir,
        max_n_res=args.max_n_res,
    )

    # 3. Three-stage template training schedule
    total_epochs = (
        args.stage1_epochs
        + args.stage2_epochs
        + args.stage3_epochs
    )

    class StagedDataLoader(DataLoader):

        def __iter__(self):

            # Update before workers start loading this epoch's batches
            epoch = trainer.current_epoch

            if epoch < args.stage1_epochs:
                stage = 1  # 100% MD templates

            elif epoch < args.stage1_epochs + args.stage2_epochs:
                stage = 2  # 50% MD, 50% AF2 templates

            else:
                stage = 3  # 100% AF2 templates

            self.dataset.epoch.fill_(epoch)
            self.dataset.stage.fill_(stage)

            print(f"[train] Epoch {epoch + 1}/{total_epochs}, Stage {stage}")

            return super().__iter__()

    train_loader = StagedDataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collate_padded,
        drop_last=False,
        persistent_workers=args.num_workers > 0,
    )

    # 4. Validation dataset
    # Always use AF2 templates to match inference conditions
    val_ds = ProteinEnsembleDataset(
        args.val_data_dir,
        max_n_res=args.max_n_res,
    )

    val_ds.stage.fill_(3)

    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collate_padded,
        drop_last=False,
        persistent_workers=args.num_workers > 0,
    )

    # 5. Save the three best validation checkpoints and latest checkpoint
    checkpoint = ModelCheckpoint(
        dirpath=args.output_dir,
        monitor="val/nll",
        mode="min",
        save_top_k=3,
        save_last=True,
        filename="nf-epoch{epoch:03d}-nll{val/nll:.4f}",
        auto_insert_metric_name=False,
    )

    # 6. Logging
    logger = CSVLogger(
        save_dir="logs",
        name="ConformFlowCartesian",
    )

    # 7. Lightning trainer
    use_gpu = torch.cuda.is_available()

    trainer = pl.Trainer(
        max_epochs=total_epochs,
        accelerator="gpu" if use_gpu else "cpu",
        devices=args.devices if use_gpu else 1,
        strategy=(
            DDPStrategy(find_unused_parameters=True)
            if use_gpu and args.devices > 1
            else "auto"
        ),
        precision="bf16-mixed" if use_gpu else "32-true",
        gradient_clip_val=1.0,
        accumulate_grad_batches=args.accumulate_grad_batches,
        log_every_n_steps=10,
        check_val_every_n_epoch=1,
        callbacks=[checkpoint],
        logger=logger,
    )

    # 8. Train or resume training
    trainer.fit(
        model,
        train_dataloaders=train_loader,
        val_dataloaders=val_loader,
        ckpt_path=args.resume_ckpt or None,
    )


if __name__ == "__main__":

    p = argparse.ArgumentParser()

    # Data directories
    p.add_argument("--train_data_dir", type=str, default="./data/train")
    p.add_argument("--val_data_dir", type=str, default="./data/val")
    p.add_argument("--output_dir", type=str, default="./model/cartesian_nf")

    # DataLoader
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--max_n_res", type=int, default=512)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)

    # Three-stage training schedule (adjustable starting values)
    p.add_argument("--stage1_epochs", type=int, default=10)
    p.add_argument("--stage2_epochs", type=int, default=10)
    p.add_argument("--stage3_epochs", type=int, default=10)

    # Flow architecture
    p.add_argument("--d_model", type=int, default=256)
    p.add_argument("--n_heads", type=int, default=8)
    p.add_argument("--n_big_blocks", type=int, default=8)
    p.add_argument("--n_layers", type=int, default=3)

    # Optimiser
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-5)
    p.add_argument("--warmup_steps", type=int, default=500)
    p.add_argument("--accumulate_grad_batches", type=int, default=4)
    p.add_argument("--devices", type=int, default=1)
    # Checkpoint
    p.add_argument("--resume_ckpt", type=str, default="")

    main(p.parse_args())
