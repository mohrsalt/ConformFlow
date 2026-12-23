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

from conformflow import ConformFlowLatentNF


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
# Output path helpers
# ──────────────────────────────────────────────────────────────────────────────

def make_task_dir(result_base: str, task: str, protein_name: str) -> Path:
    """Ensure and return ``{result_base}/{task}/{protein_name}/`` ."""
    p = Path(result_base) / task / protein_name
    p.mkdir(parents=True, exist_ok=True)
    return p
