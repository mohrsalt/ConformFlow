"""Shared inference utilities for the Cartesian normalizing flow."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from conformflow import ConformFlowLatentNF


# ──────────────────────────────────────────────────────────────────────────────
# Amino acid and atom37 ordering
# ──────────────────────────────────────────────────────────────────────────────

AA_TO_IDX = {
    'A': 0,  'R': 1,  'N': 2,  'D': 3,  'C': 4,
    'Q': 5,  'E': 6,  'G': 7,  'H': 8,  'I': 9,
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

ATOM37_NAMES = [
    "N", "CA", "C", "CB", "O", "CG", "CG1", "CG2",
    "OG", "OG1", "SG", "CD", "CD1", "CD2", "ND1", "ND2",
    "OD1", "OD2", "SD", "CE", "CE1", "CE2", "CE3", "NE",
    "NE1", "NE2", "OE1", "OE2", "CH2", "NH1", "NH2",
    "OH", "CZ", "CZ2", "CZ3", "NZ", "OXT",
]


def tokenize_sequence(seq_str: str) -> np.ndarray:
    return np.array(
        [AA_TO_IDX.get(c.upper(), 20) for c in seq_str],
        dtype=np.int64,
    )


def detokenize_sequence(seq_idx: np.ndarray) -> str:
    return "".join(IDX_TO_AA[int(i)] for i in seq_idx)


# ──────────────────────────────────────────────────────────────────────────────
# Model loading
# ──────────────────────────────────────────────────────────────────────────────

def load_flow(
    nf_checkpoint: str,
    device: torch.device,
    freeze: bool = True,
) -> ConformFlowLatentNF:

    print(f"[nf] Loading {nf_checkpoint}")

    model = ConformFlowLatentNF.load_from_checkpoint(
        nf_checkpoint,
        map_location="cpu",
    )

    model.eval().float().to(device)

    if freeze:
        model.requires_grad_(False)

    # Return the entire Lightning module so that sample()
    # includes coordinate postprocessing and Jacobian corrections.
    return model


# ──────────────────────────────────────────────────────────────────────────────
# Load cached conditioning features for one protein
# ──────────────────────────────────────────────────────────────────────────────

def load_protein_features(
    protein_dir: str,
    device: torch.device,
) -> dict:

    protein_dir = Path(protein_dir)

    # 1. Sequence and target atom37 topology
    with np.load(protein_dir / "topology.npz") as topology:

        seq = torch.tensor(
            topology["seq"], dtype=torch.long
        )

        atom_mask = torch.tensor(
            topology["atom_mask"], dtype=torch.bool
        )

    L = len(seq)

    # 2. Cached ESM-2 embeddings
    esm2 = torch.load(
        protein_dir / "esm2.pt",
        map_location="cpu",
        weights_only=True,
    )

    # 3. Cached MHT atom embeddings
    mht_data = torch.load(
        protein_dir / "mht.pt",
        map_location="cpu",
        weights_only=True,
    )

    mht = mht_data["atom_embeddings"]

    # 4. Cached ProtFormer embeddings from K AF2 templates
    templates = torch.load(
        protein_dir / "protformer_af2" / "templates.pt",
        map_location="cpu",
        weights_only=True,
    )

    # 5. Check feature dimensions
    if atom_mask.shape != (L, 37):
        raise ValueError("Expected atom_mask [L, 37]")

    if esm2.shape != (L, 1280):
        raise ValueError("Expected ESM-2 embeddings [L, 1280]")

    if mht.shape != (L, 37, 512):
        raise ValueError("Expected MHT embeddings [L, 37, 512]")

    if templates.shape != (5, L, 640):
        raise ValueError("Expected ProtFormer embeddings [5, L, 640]")

    if not atom_mask[0, :3].all():
        raise ValueError("First residue requires N, CA and C")

    # No residue padding for a single test protein
    residue_mask = torch.ones(L, dtype=torch.bool)

    return {
        "seq": seq.to(device),                       # [L]
        "atom_mask": atom_mask.to(device),           # [L, 37]
        "residue_mask": residue_mask.to(device),     # [L]
        "esm2": esm2.float().to(device),             # [L, 1280]
        "mht": mht.float().to(device),               # [L, 37, 512]
        "templates": templates.float().to(device),   # [5, L, 640]
    }


# ──────────────────────────────────────────────────────────────────────────────
# Expand conditioning features for batched sampling
# ──────────────────────────────────────────────────────────────────────────────

def make_inference_batch(features: dict, batch_size: int) -> dict:
    """Reuse the same conditioning features for every generated sample."""

    return {
        key: value.unsqueeze(0).expand(batch_size, *value.shape)
        for key, value in features.items()
    }


# ──────────────────────────────────────────────────────────────────────────────
# Build heavy-atom topology
# ──────────────────────────────────────────────────────────────────────────────

def _build_topology(seq_str: str, atom_mask: np.ndarray):

    import mdtraj as md

    top = md.Topology()
    chain = top.add_chain()

    for i, aa in enumerate(seq_str):

        res_name = AA_3_LETTER[aa]
        residue = top.add_residue(res_name, chain, resSeq=i + 1)

        for j, atom_name in enumerate(ATOM37_NAMES):

            # Skip nonexistent atom37 slots
            if not atom_mask[i, j]:
                continue

            element = md.element.Element.getBySymbol(atom_name[0])

            top.add_atom(atom_name, element, residue)

    top.create_standard_bonds()

    return top


# ──────────────────────────────────────────────────────────────────────────────
# Save generated conformations as XTC and PDB
# ──────────────────────────────────────────────────────────────────────────────

def save_xtc_and_pdb(
    coords: np.ndarray,         # [T, L, 37, 3] in Å
    seq_str: str,
    atom_mask: np.ndarray,      # [L, 37]
    xtc_path: Path,
    pdb_path: Path,
) -> None:

    import mdtraj as md

    L = len(seq_str)

    if coords.shape[1:] != (L, 37, 3):
        raise ValueError("Expected coordinates [T, L, 37, 3]")

    if atom_mask.shape != (L, 37):
        raise ValueError("Expected atom_mask [L, 37]")

    atom_mask = atom_mask.astype(bool)

    # Keep all physical atoms, including the three frame-defining atoms.
    # Use atom_mask here, not dof_mask.
    coords_flat = coords[:, atom_mask, :]             # [T, N_atoms, 3]

    # MDTraj expects coordinates in nm
    coords_nm = coords_flat.astype(np.float32) / 10.0

    top = _build_topology(seq_str, atom_mask)

    traj = md.Trajectory(coords_nm, top)

    xtc_path = Path(xtc_path)
    pdb_path = Path(pdb_path)

    xtc_path.parent.mkdir(parents=True, exist_ok=True)
    pdb_path.parent.mkdir(parents=True, exist_ok=True)

    traj[0].save_pdb(str(pdb_path))
    traj.save_xtc(str(xtc_path))


# ──────────────────────────────────────────────────────────────────────────────
# Output directory
# ──────────────────────────────────────────────────────────────────────────────

def make_task_dir(
    result_base: str,
    task: str,
    protein_name: str,
) -> Path:

    output_dir = Path(result_base) / task / protein_name
    output_dir.mkdir(parents=True, exist_ok=True)

    return output_dir
