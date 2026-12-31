"""
Generate independent protein conformations and their corrected log q(x).

Outputs:
    sample.npy       [N, L, 37, 3] local Cartesian coordinates in Å
    log_q.npy        [N] corrected log probability densities
    atom_mask.npy    [L, 37] valid heavy-atom mask
    sample.xtc       generated conformational ensemble
    first_frame.pdb  first generated conformation
    sequence.txt     protein sequence
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch
from tqdm import tqdm

from inference_utils import (
    load_flow,
    load_protein_features,
    make_inference_batch,
    detokenize_sequence,
    save_xtc_and_pdb,
    make_task_dir,
)


# ──────────────────────────────────────────────────────────────────────────────
# Batched conformational sampling
# ──────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def sample_conformations(
    model,
    features: dict,
    n_samples: int,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:

    all_coords = []
    all_log_q = []

    n_done = 0

    with tqdm(total=n_samples, desc="Sampling") as pbar:

        while n_done < n_samples:

            # Handle the final incomplete batch
            b = min(batch_size, n_samples - n_done)

            # Same cached embeddings for every conformation
            batch = make_inference_batch(features, b)

            # Gaussian noise → local Cartesian coordinates
            # Includes inverse flow, coordinate postprocessing
            # and all Jacobian corrections
            coords, log_q = model.sample(batch)

            # Check numerical stability
            if not torch.isfinite(coords).all():
                raise ValueError("Non-finite generated coordinates")

            if not torch.isfinite(log_q).all():
                raise ValueError("Non-finite log densities")

            # Move generated samples to CPU
            all_coords.append(coords.float().cpu().numpy())
            all_log_q.append(log_q.float().cpu().numpy())

            n_done += b
            pbar.update(b)

    coords = np.concatenate(all_coords, axis=0)
    log_q = np.concatenate(all_log_q, axis=0)

    return coords, log_q


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main(args):

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # 1. Reproducible Gaussian sampling
    # torch.manual_seed(args.seed)

    # 2. Load trained model
    model = load_flow(args.nf_checkpoint, device)

    # 3. Load cached features once per test protein
    features = load_protein_features(
        args.protein_dir,
        device,
    )

    seq_idx = features["seq"].cpu().numpy()
    seq_str = detokenize_sequence(seq_idx)
    atom_mask = features["atom_mask"].cpu().numpy()

    L = len(seq_str)
    N_atoms = int(atom_mask.sum())
    K = features["templates"].shape[0]

    print(f"[protein] {args.protein_name}")
    print(f"[residues] {L}")
    print(f"[heavy atoms] {N_atoms}")
    print(f"[valid DOFs] {3 * N_atoms - 6}")
    print(f"[templates] {K}")
    print(f"[samples] {args.n_samples}")

    # 4. Generate conformations and corrected log q(x)
    t0 = time.time()

    coords, log_q = sample_conformations(
        model=model,
        features=features,
        n_samples=args.n_samples,
        batch_size=args.batch_size,
    )

    elapsed = time.time() - t0

    print(f"[time] {elapsed:.2f} seconds")
    print(f"[time per sample] {elapsed / args.n_samples:.4f} seconds")

    # 5. Create output directory
    output_dir = make_task_dir(
        args.result_base,
        "sample",
        args.protein_name,
    )

    # 6. Save coordinates and corresponding log densities
    # Use these unrounded coordinates for physical reweighting.
    np.save(output_dir / "sample.npy", coords)
    np.save(output_dir / "log_q.npy", log_q)
    np.save(output_dir / "atom_mask.npy", atom_mask)

    # 7. Save protein sequence
    (output_dir / "sequence.txt").write_text(seq_str + "\n")

    # 8. Save XTC and first-frame PDB for visualisation
    save_xtc_and_pdb(
        coords=coords,
        seq_str=seq_str,
        atom_mask=atom_mask,
        xtc_path=output_dir / "sample.xtc",
        pdb_path=output_dir / "first_frame.pdb",
    )

    print(f"[coordinates] {coords.shape}")
    print(f"[log q] {log_q.shape}")
    print(f"[mean log q] {log_q.mean():.4f}")
    print(f"[output] {output_dir}")


# ──────────────────────────────────────────────────────────────────────────────
# Arguments
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    p = argparse.ArgumentParser()

    p.add_argument("--protein_dir", type=str, required=True)
    p.add_argument("--protein_name", type=str, required=True)
    p.add_argument("--nf_checkpoint", type=str, required=True)

    p.add_argument("--result_base", type=str, default="./results")
    p.add_argument("--n_samples", type=int, default=2000)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)

    main(p.parse_args())
