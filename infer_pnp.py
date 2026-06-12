"""
Plug-and-play conditional sampling under a soft geometric constraint.

Targets the posterior
    π_σ(y | s, v) ∝ p_θ(y | s) · exp(-(f(g(y)) - v)² / (2 σ²))
where ``g = decoder``, ``f`` is a user-specified differentiable
observable on backbone coordinates, and ``v`` is the target value.

Sampling is unadjusted Langevin (ULA) on the latent ``y``:

    y_{t+1} = y_t + η · ∇_y log π_σ(y_t) + √(2 η T) · ξ_t,
              ξ_t ~ N(0, I),

with the constraint score obtained by autograd through the frozen
decoder. The user only needs to provide ``f``.

Three example feature functions are included (``rg``, ``eed``,
``rmsd_to_native``). Add new ones by editing the ``FEATURES`` dict.

Outputs (under ./{result_base}/{protein_name}/pnp/)::

    sample.npy        (K, L, 3, 3) final backbone coords in Å
    sample.xtc        all K samples as a trajectory (O inferred)
    first_frame.pdb   first sample as PDB
    sequence.txt      input sequence
    stats.json        feature value distribution, |f - v| stats,
                      hyperparameters

Usage::

    # Rg = 12 Å on a user-provided sequence
    python infer_pnp.py --sequence MKTVRQ... --protein_name myprot \\
        --ae_checkpoint /path/to/ae.ckpt --nf_checkpoint /path/to/nf.ckpt \\
        --feature rg --target 12.0

    # RMSD-to-native of 2.5 Å vs a reference PDB
    python infer_pnp.py --sequence MKTVRQ... --protein_name myprot \\
        --ae_checkpoint /ae.ckpt --nf_checkpoint /nf.ckpt \\
        --feature rmsd_to_native --target 2.5 --native_pdb my_native.pdb
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from inference_utils import (
    load_autoencoder, load_flow,
    tokenize_sequence,
    save_xtc_and_pdb, load_pdb_backbone,
    make_task_dir,
)


# ══════════════════════════════════════════════════════════════════════════════
# USER-DEFINED FEATURE FUNCTIONS
# ──────────────────────────────────────────────────────────────────────────────
# A feature function takes a backbone tensor of shape (B, L, 3, 3) on CUDA and
# returns a (B,) tensor. It must be differentiable so autograd through
# torch.linalg / torch.cat / etc. works.
# ══════════════════════════════════════════════════════════════════════════════

def rg_ca(coords: torch.Tensor) -> torch.Tensor:
    """Radius of gyration over CA atoms. coords: (B, L, 3, 3) → (B,) in Å."""
    ca = coords[:, :, 1, :]                                  # (B, L, 3)
    com = ca.mean(dim=1, keepdim=True)
    return torch.sqrt(((ca - com) ** 2).sum(dim=-1).mean(dim=-1) + 1e-12)


def eed_ca(coords: torch.Tensor) -> torch.Tensor:
    """End-to-end CA distance. coords: (B, L, 3, 3) → (B,) in Å."""
    ca = coords[:, :, 1, :]
    return torch.linalg.norm(ca[:, 0] - ca[:, -1], dim=-1)


def make_rmsd_to_native(native_ca_t: torch.Tensor):
    """Build a differentiable CA-RMSD-to-native function via Kabsch SVD."""
    q_c = native_ca_t - native_ca_t.mean(dim=0, keepdim=True)        # (L, 3)

    def f(coords: torch.Tensor) -> torch.Tensor:
        ca = coords[:, :, 1, :]
        p_c = ca - ca.mean(dim=1, keepdim=True)
        H = torch.einsum("bli,lj->bij", p_c, q_c)
        U, _, Vh = torch.linalg.svd(H)
        det = torch.det(Vh.transpose(-1, -2) @ U.transpose(-1, -2))
        D = torch.eye(3, device=coords.device, dtype=coords.dtype) \
            .unsqueeze(0).repeat(coords.shape[0], 1, 1)
        D[:, 2, 2] = torch.sign(det)
        R = Vh.transpose(-1, -2) @ D @ U.transpose(-1, -2)
        p_aligned = torch.einsum("bij,blj->bli", R, p_c)
        return torch.sqrt(((p_aligned - q_c) ** 2).sum(dim=-1).mean(dim=-1) + 1e-12)

    return f


# A registry the CLI selects from. Edit / extend freely.
FEATURES: dict[str, dict] = {
    "rg":  {"label": "Rg of CA (Å)",       "needs_native": False},
    "eed": {"label": "End-to-end CA (Å)",  "needs_native": False},
    "rmsd_to_native": {"label": "RMSD to native CA (Å)", "needs_native": True},
}


# ══════════════════════════════════════════════════════════════════════════════
# Log-π builder + ULA
# ══════════════════════════════════════════════════════════════════════════════

def log_pi_y(flow, decoder, y, seq, pad_mask, feature_fn, v: float, sigma: float):
    """∑_b log p_θ(y_b) - (f(g(y_b)) - v)² / (2 σ²)."""
    log_p = flow.log_prob(y, seq, pad_mask)                  # (B,)
    coords = decoder.decode(y, attention_mask=~pad_mask)["bb_pred"]
    f_val = feature_fn(coords)                               # (B,)
    constraint = -0.5 * ((f_val - v) ** 2) / (sigma ** 2)
    return (log_p + constraint).sum()


def _chunked_force(builder, x, chunk):
    if chunk is None or x.shape[0] <= chunk:
        x_g = x.detach().requires_grad_(True)
        log_pi = builder(x_g, 0, x.shape[0])
        (g,) = torch.autograd.grad(log_pi, x_g)
        return g.detach()
    parts = []
    for s in range(0, x.shape[0], chunk):
        e = min(s + chunk, x.shape[0])
        x_g = x[s:e].detach().requires_grad_(True)
        log_pi = builder(x_g, s, e)
        (g,) = torch.autograd.grad(log_pi, x_g)
        parts.append(g.detach())
    return torch.cat(parts, dim=0)


def ula(force_fn, x_init, n_steps, dt, temperature):
    x = x_init.detach().clone()
    noise_scale = float(np.sqrt(2.0 * dt * temperature))
    pbar = tqdm(total=n_steps, desc=f"ULA dt={dt}")
    for _ in range(n_steps):
        force = force_fn(x)
        with torch.no_grad():
            x = x + dt * force + noise_scale * torch.randn_like(x)
            if not torch.isfinite(x).all():
                bad = (~torch.isfinite(x)).any(dim=tuple(range(1, x.ndim)))
                x[bad] = torch.randn_like(x[bad])
        pbar.update(1)
    pbar.close()
    return x.detach()


@torch.no_grad()
def decode_y(decoder, y, pad_mask, batch_size: int) -> np.ndarray:
    n = y.shape[0]
    out = []
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        bb = decoder.decode(y[s:e], attention_mask=~pad_mask[s:e])["bb_pred"]
        out.append(bb.float().cpu().numpy())
    return np.concatenate(out, axis=0)


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _, decoder, M_ae = load_autoencoder(args.ae_checkpoint, device, freeze=True)
    flow,       M_nf = load_flow(args.nf_checkpoint, device, freeze=True)
    if M_ae != M_nf:
        raise ValueError(f"AE M ({M_ae}) != NF M ({M_nf}); checkpoints don't match.")
    M = M_ae

    # ── Sequence and CV ────────────────────────────────────────────────────
    seq_str = args.sequence.strip().upper()
    if not seq_str:
        raise ValueError("Pass --sequence with an AA string.")
    seq_idx = tokenize_sequence(seq_str)
    L = len(seq_idx)
    print(f"[seq] L={L}  '{seq_str}'")

    if args.feature not in FEATURES:
        raise ValueError(f"Unknown --feature {args.feature}; "
                         f"available: {list(FEATURES)}")
    feat_meta = FEATURES[args.feature]

    if args.feature == "rg":
        feature_fn = rg_ca
    elif args.feature == "eed":
        feature_fn = eed_ca
    elif args.feature == "rmsd_to_native":
        if not args.native_pdb:
            raise ValueError("--feature rmsd_to_native requires --native_pdb.")
        native_seq, native_coords = load_pdb_backbone(args.native_pdb)
        if len(native_seq) != L:
            raise ValueError(
                f"Native PDB has L={len(native_seq)} but --sequence has L={L}."
            )
        native_ca = native_coords[0, :, 1, :].astype(np.float32)
        feature_fn = make_rmsd_to_native(
            torch.from_numpy(native_ca).float().to(device),
        )
    else:                                                     # placeholder
        raise NotImplementedError(args.feature)

    # ── Build K parallel ULA chains ────────────────────────────────────────
    K = args.n_samples
    seq_t = torch.from_numpy(seq_idx).long().to(device)
    pad_t = torch.zeros(L, dtype=torch.bool, device=device)
    seq_K = seq_t.unsqueeze(0).expand(K, -1).contiguous()
    pad_K = pad_t.unsqueeze(0).expand(K, -1).contiguous()

    # Init from IID flow samples.
    with torch.no_grad():
        y_init = []
        for s in range(0, K, args.chain_batch_size):
            e = min(s + args.chain_batch_size, K)
            y_init.append(flow.sample(seq_K[s:e], pad_K[s:e]))
        y_init = torch.cat(y_init, dim=0)

    def builder(x_g, s, e):
        return log_pi_y(
            flow, decoder, x_g, seq_K[s:e], pad_K[s:e],
            feature_fn, v=args.target, sigma=args.sigma,
        )

    def force_fn(x):
        return _chunked_force(builder, x, chunk=args.chain_batch_size)

    print(f"[pnp] feature = {args.feature} ({feat_meta['label']}), "
          f"target = {args.target}, σ = {args.sigma}, "
          f"dt = {args.dt}, T = {args.temp}, n_steps = {args.n_steps}, K = {K}")
    y_final = ula(
        force_fn=force_fn, x_init=y_init,
        n_steps=args.n_steps, dt=args.dt, temperature=args.temp,
    )

    # ── Final decode + feature value ───────────────────────────────────────
    coords = decode_y(decoder, y_final, pad_K, args.chain_batch_size)
    with torch.no_grad():
        f_vals = feature_fn(
            torch.from_numpy(coords).float().to(device),
        ).float().cpu().numpy()
    abs_err = np.abs(f_vals - args.target)
    print(f"[pnp] f mean  = {f_vals.mean():.3f},  std = {f_vals.std():.3f}")
    print(f"[pnp] |f-v|   = {abs_err.mean():.3f} ± {abs_err.std():.3f}")

    # ── Save ────────────────────────────────────────────────────────────────
    if not args.protein_name:
        raise ValueError("Pass --protein_name.")
    out_dir = make_task_dir(args.result_base, "pnp", args.protein_name)
    np.save(out_dir / "sample.npy", coords.astype(np.float32))
    with open(out_dir / "sequence.txt", "w") as f:
        f.write(seq_str + "\n")
    save_xtc_and_pdb(
        coords, seq_str,
        xtc_path=out_dir / "sample.xtc",
        pdb_path=out_dir / "first_frame.pdb",
    )
    stats = {
        "protein":      args.protein_name,
        "L":            int(L),
        "latent_dim":   int(M),
        "feature":      args.feature,
        "feature_label": feat_meta["label"],
        "target":       float(args.target),
        "sigma":        float(args.sigma),
        "dt":           float(args.dt),
        "temperature":  float(args.temp),
        "n_steps":      int(args.n_steps),
        "K_chains":     int(K),
        "feature_values":    [float(x) for x in f_vals],
        "abs_err_mean":      float(abs_err.mean()),
        "abs_err_std":       float(abs_err.std()),
        "abs_err_min":       float(abs_err.min()),
        "abs_err_max":       float(abs_err.max()),
    }
    with open(out_dir / "stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    print(f"[saved] sample.npy   : {out_dir/'sample.npy'}  shape {coords.shape}")
    print(f"[saved] sample.xtc   : {out_dir/'sample.xtc'}")
    print(f"[saved] first_frame  : {out_dir/'first_frame.pdb'}")
    print(f"[saved] stats.json   : {out_dir/'stats.json'}")
    print("[done]")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sequence",      type=str, required=True)
    p.add_argument("--protein_name",  type=str, required=True)
    p.add_argument("--result_base",   type=str, default="./result")
    p.add_argument("--ae_checkpoint", type=str,
                   default="./model/Latent_4/autoencoder/last.ckpt")
    p.add_argument("--nf_checkpoint", type=str,
                   default="./model/Latent_4/nf/last.ckpt")

    p.add_argument("--feature", type=str, default="rg", choices=list(FEATURES.keys()),
                   help="Geometric observable to constrain. Edit the FEATURES "
                        "dict in this file to register a new one.")
    p.add_argument("--target",  type=float, required=True,
                   help="Target value v for the feature.")
    p.add_argument("--native_pdb", type=str, default="",
                   help="Required when --feature rmsd_to_native.")

    p.add_argument("--sigma",   type=float, default=0.2)
    p.add_argument("--dt",      type=float, default=5e-4)
    p.add_argument("--temp",    type=float, default=1.0)
    p.add_argument("--n_steps", type=int,   default=400)
    p.add_argument("--n_samples", type=int, default=200,
                   help="Number of parallel ULA chains (= number of final samples).")
    p.add_argument("--chain_batch_size", type=int, default=32,
                   help="Chains processed in parallel per autograd call.")
    main(p.parse_args())
