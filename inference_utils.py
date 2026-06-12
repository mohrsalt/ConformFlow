"""
Shared utilities for the user-facing inference scripts
(``infer_encode.py``, ``infer_sample.py``, ``infer_pnp.py``).

Provides:
  - AA tokeniser (matches the encoder's vocabulary, 0..19 + 20 = X/PAD).
  - Model loading helpers for the frozen-both autoencoder and the
    sequence-conditioned latent normalising flow.
  - Batched oxygen inference from (N, CA, C) backbone frames, ported
    from ESM3's ``ProteinChain.infer_oxygen`` (Gram-Schmidt frame from
    CA, C, N_next; apply a fixed local-frame O vector). Vectorised
    over (B, L) so we can handle a whole sample ensemble in one shot.
  - XTC + PDB output via mdtraj (positions in nm internally, Å on
    disk for the saved .npy).

External deps: ``numpy``, ``torch``, ``mdtraj`` (only used for
trajectory I/O).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from conformflow import ConformFlowAutoencoder, ConformFlowLatentNF


# ──────────────────────────────────────────────────────────────────────────────
# AA tokeniser (must match encoder.encode's expected vocabulary)
# ──────────────────────────────────────────────────────────────────────────────

AA_TO_IDX = {
    'A':  0, 'R':  1, 'N':  2, 'D':  3, 'C':  4,
    'Q':  5, 'E':  6, 'G':  7, 'H':  8, 'I':  9,
    'L': 10, 'K': 11, 'M': 12, 'F': 13, 'P': 14,
    'S': 15, 'T': 16, 'W': 17, 'Y': 18, 'V': 19,
    'X': 20,
}
IDX_TO_AA = {v: k for k, v in AA_TO_IDX.items()}

AA_3_LETTER = {
    'A': 'ALA', 'R': 'ARG', 'N': 'ASN', 'D': 'ASP', 'C': 'CYS',
    'Q': 'GLN', 'E': 'GLU', 'G': 'GLY', 'H': 'HIS', 'I': 'ILE',
    'L': 'LEU', 'K': 'LYS', 'M': 'MET', 'F': 'PHE', 'P': 'PRO',
    'S': 'SER', 'T': 'THR', 'W': 'TRP', 'Y': 'TYR', 'V': 'VAL',
    'X': 'UNK',
}


def tokenize_sequence(seq_str: str) -> np.ndarray:
    """AA string → (L,) int64 numpy array. Unknown letters become X (20)."""
    return np.array([AA_TO_IDX.get(c.upper(), 20) for c in seq_str], dtype=np.int64)


def detokenize_sequence(seq_idx: np.ndarray) -> str:
    """(L,) int array → AA string. Inverse of ``tokenize_sequence``."""
    return "".join(IDX_TO_AA[int(i)] for i in seq_idx)


# ──────────────────────────────────────────────────────────────────────────────
# Model loading
# ──────────────────────────────────────────────────────────────────────────────

def load_autoencoder(ae_checkpoint: str, device: torch.device,
                     freeze: bool = True):
    """Load the ConformFlowAutoencoder and return (encoder, decoder, M)."""
    print(f"[ae] Loading {ae_checkpoint}")
    ae = ConformFlowAutoencoder.load_from_checkpoint(
        ae_checkpoint, map_location="cpu",
    )
    encoder = ae.model.encoder
    decoder = ae.model.decoder
    M = int(ae.hparams.latent_dim)
    del ae
    encoder.eval().float().to(device)
    decoder.eval().float().to(device)
    if freeze:
        for p in encoder.parameters(): p.requires_grad = False
        for p in decoder.parameters(): p.requires_grad = False
    print(f"[ae] latent_dim M = {M}")
    return encoder, decoder, M


def load_flow(nf_checkpoint: str, device: torch.device, freeze: bool = True):
    """Load the ConformFlowLatentNF and return the flow + its M."""
    print(f"[nf] Loading {nf_checkpoint}")
    nf = ConformFlowLatentNF.load_from_checkpoint(
        nf_checkpoint, map_location="cpu",
    )
    flow = nf.flow
    M = int(nf.hparams.latent_dim)
    del nf
    flow.eval().float().to(device)
    if freeze:
        for p in flow.parameters(): p.requires_grad = False
    print(f"[nf] latent_dim M = {M}")
    return flow, M


# ──────────────────────────────────────────────────────────────────────────────
# Batched oxygen inference (from ESM3 ProteinChain.infer_oxygen, vectorised)
# ──────────────────────────────────────────────────────────────────────────────

# Local-frame O vector — same constant used by ESM3's `infer_oxygen`.
ESM3_O_VECTOR = np.array([0.6240, -1.0613, 0.0103], dtype=np.float64)


def infer_oxygen_batch(coords_NCAC: np.ndarray) -> np.ndarray:
    """Infer the oxygen position for every residue in a batched backbone.

    Parameters
    ----------
    coords_NCAC : (B, L, 3, 3) float array
        Per-residue (N, CA, C) coordinates in Å. Atom axis order
        ``[N, CA, C]``.

    Returns
    -------
    coords_NCACO : (B, L, 4, 3) float array
        Same input with an inferred O atom appended along the atom
        axis, so the final order is ``[N, CA, C, O]``.

    Notes
    -----
    Direct vectorisation of ESM3's per-frame ``infer_oxygen``:

    >>> N_next = np.roll(N, -1, axis=1)               # next residue's N
    >>> frame  = GramSchmidt(origin=CA, axis1=C, axis2=N_next)
    >>> O      = frame.apply(O_vector)

    For the last residue, the "next N" is undefined; we fall back to
    placing O along the same C → O direction as the second-to-last
    residue (a small approximation; only the C-terminal O is affected).
    """
    if coords_NCAC.ndim != 4 or coords_NCAC.shape[2:] != (3, 3):
        raise ValueError(
            f"Expected (B, L, 3, 3); got shape {coords_NCAC.shape}"
        )

    coords = coords_NCAC.astype(np.float64)
    N  = coords[:, :, 0, :]                              # (B, L, 3)
    CA = coords[:, :, 1, :]
    C  = coords[:, :, 2, :]
    B, L, _ = N.shape

    # N from residue i+1; last entry will be wrong (rolled-around), fixed below.
    N_next = np.roll(N, -1, axis=1)

    # Gram-Schmidt frame at CA: e1 along (C - CA), e2 = comp of (N_next - CA) ⟂ e1.
    e1 = C - CA
    e1 = e1 / (np.linalg.norm(e1, axis=-1, keepdims=True) + 1e-9)

    v2 = N_next - CA
    v2 = v2 - (v2 * e1).sum(axis=-1, keepdims=True) * e1
    e2 = v2 / (np.linalg.norm(v2, axis=-1, keepdims=True) + 1e-9)

    e3 = np.cross(e1, e2, axis=-1)

    # Rotation: columns are (e1, e2, e3) → applies the local-frame vector to world.
    R = np.stack([e1, e2, e3], axis=-1)                  # (B, L, 3, 3)
    O = CA + np.einsum("blij,j->bli", R, ESM3_O_VECTOR)  # (B, L, 3)

    # Patch the last residue's O: use the same C→O offset as residue L-2,
    # since N_next isn't defined there. If L < 2, fall back to C + (1, 0, 0).
    if L >= 2:
        offset = O[:, -2, :] - C[:, -2, :]               # (B, 3)
        O[:, -1, :] = C[:, -1, :] + offset
    else:
        O[:, -1, :] = C[:, -1, :] + np.array([1.0, 0.0, 0.0])[None]

    return np.concatenate([coords, O[:, :, None, :]], axis=2).astype(coords_NCAC.dtype)


# ──────────────────────────────────────────────────────────────────────────────
# Trajectory I/O (XTC + first-frame PDB) via mdtraj
# ──────────────────────────────────────────────────────────────────────────────

def _build_topology(seq_str: str):
    """Build an (N, CA, C, O)-per-residue mdtraj topology for the given sequence."""
    import mdtraj as md

    top = md.Topology()
    chain = top.add_chain()
    for i, aa in enumerate(seq_str.upper()):
        res_name = AA_3_LETTER.get(aa, "UNK")
        res = top.add_residue(res_name, chain, resSeq=i + 1)
        for atom_name, elem_symbol in [("N", "N"), ("CA", "C"),
                                       ("C", "C"), ("O", "O")]:
            top.add_atom(atom_name, md.element.Element.getBySymbol(elem_symbol), res)
    return top


def save_xtc_and_pdb(coords_NCAC: np.ndarray, seq_str: str,
                      xtc_path: Path, pdb_path: Path) -> None:
    """Save the ensemble as ``samples.xtc`` and the first frame as ``first_frame.pdb``.

    coords_NCAC : (T, L, 3, 3) in Å. Oxygen is inferred here.
    seq_str     : AA letter string of length L (must match L).
    """
    import mdtraj as md

    if len(seq_str) != coords_NCAC.shape[1]:
        raise ValueError(
            f"Sequence length {len(seq_str)} != coords L {coords_NCAC.shape[1]}"
        )

    coords_NCACO = infer_oxygen_batch(coords_NCAC.astype(np.float32))   # (T, L, 4, 3)
    coords_nm = coords_NCACO / 10.0                                     # Å → nm
    T, L, _, _ = coords_nm.shape
    coords_flat = coords_nm.reshape(T, L * 4, 3)

    top = _build_topology(seq_str)
    traj = md.Trajectory(coords_flat, top)

    xtc_path = Path(xtc_path); pdb_path = Path(pdb_path)
    xtc_path.parent.mkdir(parents=True, exist_ok=True)
    pdb_path.parent.mkdir(parents=True, exist_ok=True)
    traj[0].save_pdb(str(pdb_path))
    traj.save_xtc(str(xtc_path))


# ──────────────────────────────────────────────────────────────────────────────
# PDB → (sequence, (1, L, 3, 3) backbone) for the encode script
# ──────────────────────────────────────────────────────────────────────────────

_AA_3_TO_1 = {v: k for k, v in AA_3_LETTER.items()}


def load_pdb_backbone(pdb_path: str) -> tuple[str, np.ndarray]:
    """Load a single-chain PDB (or first chain) and return (seq, coords).

    Returns
    -------
    seq_str : 1-letter AA string of length L.
    coords  : (1, L, 3, 3) float32 array in Å, atom order [N, CA, C].
    """
    import mdtraj as md

    traj = md.load_pdb(str(pdb_path))
    top  = traj.topology
    # Use the first frame; convert nm → Å.
    xyz_A = traj.xyz[0] * 10.0

    seq_chars: list[str] = []
    backbone_idx: list[list[int]] = []
    for res in top.residues:
        atoms = {a.name: a.index for a in res.atoms}
        if not {"N", "CA", "C"}.issubset(atoms):
            continue
        aa = _AA_3_TO_1.get(res.name.strip().upper(), "X")
        seq_chars.append(aa)
        backbone_idx.append([atoms["N"], atoms["CA"], atoms["C"]])

    if not backbone_idx:
        raise RuntimeError(f"No (N, CA, C) backbone found in {pdb_path}.")

    idx = np.array(backbone_idx, dtype=np.int64)        # (L, 3)
    coords = xyz_A[idx]                                  # (L, 3, 3)
    return "".join(seq_chars), coords.astype(np.float32)[None]   # (1, L, 3, 3)


# ──────────────────────────────────────────────────────────────────────────────
# Output path helpers
# ──────────────────────────────────────────────────────────────────────────────

def make_task_dir(result_base: str, task: str, protein_name: str) -> Path:
    """Ensure and return ``{result_base}/{task}/{protein_name}/`` ."""
    p = Path(result_base) / task / protein_name
    p.mkdir(parents=True, exist_ok=True)
    return p
