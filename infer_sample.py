"""
I.i.d. ensemble sampling from the latent NF, conditioned on a sequence.

Given an AA letter string, draw ``--n_samples`` conformations from
``p_θ(y | s)``, decode them to backbone coordinates, and save:

    ./{result_base}/{protein_name}/sample/sample.npy        (N, L, 3, 3) Å
    ./{result_base}/{protein_name}/sample/sample.xtc        all samples
    ./{result_base}/{protein_name}/sample/first_frame.pdb   first sample
    ./{result_base}/{protein_name}/sample/sequence.txt      input sequence

Usage::

    python infer_sample.py --sequence MKTVRQERLKS... --protein_name myprot \\
        --ae_checkpoint /path/to/ae.ckpt --nf_checkpoint /path/to/nf.ckpt
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from inference_utils import (
    load_autoencoder, load_flow,
    tokenize_sequence,
    save_xtc_and_pdb,
    make_task_dir,
)


@torch.no_grad()
def sample_and_decode(flow, decoder, seq_idx: np.ndarray,
                       n_samples: int, batch_size: int,
                       device: torch.device) -> np.ndarray:
    """Returns (N, L, 3, 3) backbone coords in Å."""
    L = seq_idx.shape[0]
    seq_t = torch.from_numpy(seq_idx).long().to(device)
    out_frames = []
    n_done = 0
    pbar = tqdm(total=n_samples, desc="sample+decode")
    while n_done < n_samples:
        b = min(batch_size, n_samples - n_done)
        seq_b = seq_t.unsqueeze(0).expand(b, -1).contiguous()
        pad_b = torch.zeros(b, L, dtype=torch.bool, device=device)
        z = flow.sample(seq_b, pad_b)
        bb = decoder.decode(z, attention_mask=~pad_b)["bb_pred"]
        out_frames.append(bb.float().cpu().numpy())
        n_done += b
        pbar.update(b)
    pbar.close()
    return np.concatenate(out_frames, axis=0)


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _, decoder, M_ae = load_autoencoder(args.ae_checkpoint, device)
    flow, M_nf       = load_flow(args.nf_checkpoint, device)
    if M_ae != M_nf:
        raise ValueError(f"AE M ({M_ae}) != NF M ({M_nf}); checkpoints don't match.")

    seq_str = args.sequence.strip().upper()
    if not seq_str:
        raise ValueError("Pass --sequence with an AA letter string (e.g. MKTVRQ...).")
    seq_idx = tokenize_sequence(seq_str)
    L = len(seq_idx)
    print(f"[seq]   L = {L}  '{seq_str}'")

    t0 = time.time()
    coords = sample_and_decode(
        flow, decoder, seq_idx,
        n_samples=args.n_samples, batch_size=args.batch_size,
        device=device,
    )
    elapsed = time.time() - t0
    print(f"[time]  {elapsed:.2f} s total  "
          f"({elapsed / max(args.n_samples, 1) * 1e3:.2f} ms/sample)")

    protein_name = args.protein_name
    if not protein_name:
        raise ValueError("Pass --protein_name (used to name the output sub-dir).")
    out_dir = make_task_dir(args.result_base, "sample", protein_name)

    np.save(out_dir / "sample.npy", coords.astype(np.float32))
    with open(out_dir / "sequence.txt", "w") as f:
        f.write(seq_str + "\n")
    save_xtc_and_pdb(
        coords, seq_str,
        xtc_path=out_dir / "sample.xtc",
        pdb_path=out_dir / "first_frame.pdb",
    )
    print(f"[saved] sample.npy   : {out_dir/'sample.npy'}  shape {coords.shape}")
    print(f"[saved] sample.xtc   : {out_dir/'sample.xtc'}")
    print(f"[saved] first_frame  : {out_dir/'first_frame.pdb'}")
    print(f"[saved] sequence.txt : {out_dir/'sequence.txt'}")
    print("[done]")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sequence",      type=str, required=True,
                   help="AA letter string (e.g. MKTVRQERLKS...).")
    p.add_argument("--protein_name",  type=str, required=True,
                   help="Output sub-directory under --result_base.")
    p.add_argument("--result_base",   type=str, default="./result")
    p.add_argument("--ae_checkpoint", type=str,
                   default="./model/Latent_4/autoencoder/last.ckpt")
    p.add_argument("--nf_checkpoint", type=str,
                   default="./model/Latent_4/nf/last.ckpt")
    p.add_argument("--n_samples",     type=int, default=2000)
    p.add_argument("--batch_size",    type=int, default=64)
    main(p.parse_args())
