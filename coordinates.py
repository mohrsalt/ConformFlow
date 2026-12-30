import math

import torch


SCALE = 16.0


def get_dof_mask(atom_mask):

    # atom_mask: [B,L,37]
    # dof_mask:  [B,L,37,3]

    dof_mask = atom_mask.unsqueeze(-1).expand(
        -1, -1, -1, 3
    ).clone()

    # First residue Cα: fix x, y, z.
    dof_mask[:, 0, 1, :] = False

    # First residue N: fix y, z.
    dof_mask[:, 0, 0, 1:] = False

    # First residue C: fix z.
    dof_mask[:, 0, 2, 2] = False

    return dof_mask

