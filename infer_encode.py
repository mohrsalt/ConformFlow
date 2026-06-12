"""
Encode a structure to its latent embedding.

Given a structure file (PDB or a (L, 3, 3) / (T, L, 3, 3) ``.npy`` of
backbone N/CA/C in Å) and the trained frozen-both autoencoder, write
the per-residue continuous latent ``y`` to disk. The decoded
reconstruction is also saved so you can sanity-check round-trip
quality without rerunning the AE.

Outputs (under ``./{result_base}/{protein_name}/embedding/``)::

    latent.npy        (T, L, M) float32
    sequence.txt      AA string (length L)
    recon.npy         (T, L, 3, 3) float32 — decoded reconstruction (Å)
    recon.xtc         reconstructed ensemble as XTC (O inferred from N/CA/C)
    recon_first.pdb   first reconstructed frame as PDB

Usage::

    python infer_encode.py --input my_structure.pdb
    python infer_encode.py --input traj.npy --sequence MKTVRQERLKS... \\
        --protein_name my_protein --result_base ./result
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from inference_utils import (
    load_autoencoder,
    tokenize_sequence,
    load_pdb_backbone,
    save_xtc_and_pdb,
    make_task_dir,
)


@torch.no_grad()
def encode_decode(encoder, decoder, coords_NCAC: np.ndarray,
                   seq_idx: np.ndarray, device: torch.device,
                   batch_size: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """coords_NCAC: (T, L, 3, 3) in Å → (latent (T, L, M), recon (T, L, 3, 3))."""
    T, L = coords_NCAC.shape[:2]
    seq_t = torch.from_numpy(seq_idx).long().to(device)

    lat_chunks = []
    recon_chunks = []
    for s in range(0, T, batch_size):
        e = min(s + batch_size, T)
        x = torch.from_numpy(coords_NCAC[s:e]).float().to(device)
        seq_b = seq_t.unsqueeze(0).expand(e - s, -1).contiguous()
        attn  = torch.ones(e - s, L, dtype=torch.bool, device=device)
        z, _ = encoder.encode(x, attention_mask=attn)
        bb = decoder.decode(z, attention_mask=attn)["bb_pred"]
        lat_chunks.append(z.float().cpu().numpy())
        recon_chunks.append(bb.float().cpu().numpy())
    return (np.concatenate(lat_chunks, axis=0),
            np.concatenate(recon_chunks, axis=0))


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder, decoder, M = load_autoencoder(args.ae_checkpoint, device)

    # ── Load structure ──────────────────────────────────────────────────────
    inp = Path(args.input)
    if inp.suffix.lower() in {".pdb", ".cif"}:
        seq_str, coords = load_pdb_backbone(str(inp))     # coords: (1, L, 3, 3)
        if args.sequence:
            print(f"[warn] --sequence ignored; using sequence parsed from {inp}")
    elif inp.suffix.lower() == ".npy":
        if not args.sequence:
            raise ValueError(
                "An .npy structure input requires --sequence (one-letter AA string)."
            )
        arr = np.load(inp).astype(np.float32)
        if arr.ndim == 3:                                  # (L, 3, 3) — single frame
            arr = arr[None]
        if arr.ndim != 4 or arr.shape[2:] != (3, 3):
            raise ValueError(f"Expected (L, 3, 3) or (T, L, 3, 3); got {arr.shape}")
        coords = arr
        seq_str = args.sequence
    else:
        raise ValueError(f"Unsupported input suffix: {inp.suffix}")

    L = coords.shape[1]
    if len(seq_str) != L:
        raise ValueError(
            f"Sequence length ({len(seq_str)}) != structure L ({L})."
        )
    seq_idx = tokenize_sequence(seq_str)

    # nm → Å auto-detect (same convention as the eval/training scripts).
    if L > 5:
        ca0 = coords[0, :, 1, :]
        mean_bond = float(np.linalg.norm(ca0[1:5] - ca0[:4], axis=-1).mean())
        if mean_bond < 1.0:
            print(f"[input] mean CA-CA = {mean_bond:.3f} → assuming nm; scaling to Å")
            coords = coords * 10.0

    print(f"[input] L = {L}, T = {coords.shape[0]}")
    print(f"[seq]   {seq_str}")

    # ── Encode + reconstruct ────────────────────────────────────────────────
    latent, recon = encode_decode(
        encoder, decoder, coords, seq_idx, device,
        batch_size=args.batch_size,
    )

    # ── Save ────────────────────────────────────────────────────────────────
    protein_name = args.protein_name or inp.stem
    out_dir = make_task_dir(args.result_base, "embedding", protein_name)
    np.save(out_dir / "latent.npy", latent.astype(np.float32))
    np.save(out_dir / "recon.npy",  recon.astype(np.float32))
    with open(out_dir / "sequence.txt", "w") as f:
        f.write(seq_str + "\n")
    print(f"[saved] latent     : {out_dir / 'latent.npy'}  shape {latent.shape}")
    print(f"[saved] recon      : {out_dir / 'recon.npy'}   shape {recon.shape}")
    print(f"[saved] sequence   : {out_dir / 'sequence.txt'}")

    save_xtc_and_pdb(
        recon, seq_str,
        xtc_path=out_dir / "recon.xtc",
        pdb_path=out_dir / "recon_first.pdb",
    )
    print(f"[saved] trajectory : {out_dir / 'recon.xtc'}")
    print(f"[saved] first frame: {out_dir / 'recon_first.pdb'}")
    print("[done]")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=str, required=True,
                   help="Structure file: .pdb / .cif / .npy. "
                        "For .npy, also pass --sequence.")
    p.add_argument("--sequence", type=str, default="",
                   help="AA letter string (required for .npy input).")
    p.add_argument("--protein_name", type=str, default="",
                   help="Output sub-directory. Defaults to the input file stem.")
    p.add_argument("--result_base", type=str, default="./result")
    p.add_argument("--ae_checkpoint", type=str,
                   default="./model/Latent_4/autoencoder/last.ckpt",
                   help="Path to the trained ConformFlowAutoencoder .ckpt.")
    p.add_argument("--batch_size", type=int, default=32)
    main(p.parse_args())
