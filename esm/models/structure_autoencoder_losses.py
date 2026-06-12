"""Stage-1 reconstruction losses for the continuous structure autoencoder.

These implement the five losses described in Appendix A.1.7.3.1 ("Stage 1") of
"Simulating 500 million years of evolution with a language model"
(https://doi.org/10.1101/2024.07.01.600583):

  1. Backbone distance loss        (Algorithm 10)
  2. Backbone direction loss       (Algorithm 11)
  3. Binned direction classification loss
  4. Binned distance classification loss
  5. Inverse folding loss

Coordinate tensors are backbone atoms ``(B, L, 3, 3)`` in ``N, CA, C`` order.
``mask`` is a bool tensor ``(B, L)`` that is True for valid residues.
"""

import torch
import torch.nn.functional as F

from esm.utils.constants import esm3 as C

# Cbeta placement constants (Eq. 1 in the paper).
_CB_A = -0.58273431
_CB_B = 0.56802827
_CB_C = -0.54067466


def _pair_mask(mask: torch.Tensor) -> torch.Tensor:
    """(B, L) residue mask -> (B, L, L) pairwise mask."""
    return mask[:, None, :] & mask[:, :, None]


def _masked_mean(error: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.to(error.dtype)
    return (error * mask).sum() / mask.sum().clamp_min(1.0)


def backbone_distance_loss(
    pred_coords: torch.Tensor,
    true_coords: torch.Tensor,
    mask: torch.Tensor,
    clamp: float = 25.0,
) -> torch.Tensor:
    """Algorithm 10. Pairwise distance MSE over the 3 backbone atoms.

    Flattens ``(B, L, 3, 3)`` to ``(B, 3L, 3)``, builds the pairwise L2
    distance matrices, takes ``(Dpred - D)^2`` clamped to ``(5A)^2 = 25``.

    Note on the paper: Algorithm 10 writes ``Dpred = ||.||^2`` (squared
    distances), but the surrounding text says "pairwise L2 distance matrix"
    and "clamp to (5 A)^2". Read literally, the algorithm's clamp is in A^4
    and corresponds to a ~2.24 A distance tolerance, which is so tight at
    init that essentially every pair saturates the clamp and the loss
    delivers no gradient (we verified this empirically). Following the
    English text (and standard distogram-MSE practice in AF2/FAPE), we use
    *unsquared* L2 distances so the clamp at 25 = (5 A)^2 corresponds to a
    5 A distance tolerance and the loss bootstraps properly.
    """
    B, L = pred_coords.shape[:2]
    pred = pred_coords.reshape(B, L * 3, 3)
    true = true_coords.reshape(B, L * 3, 3)

    d_pred = torch.cdist(pred, pred)
    d_true = torch.cdist(true, true)
    err = (d_pred - d_true).square().clamp_max(clamp)

    atom_mask = mask[:, :, None].expand(B, L, 3).reshape(B, L * 3)
    pair_mask = atom_mask[:, None, :] & atom_mask[:, :, None]
    return _masked_mean(err, pair_mask)


def _backbone_direction_vectors(coords: torch.Tensor):
    """Six per-residue vectors from Algorithm 11 plus a per-vector validity mask.

    Returns ``(vectors, valid)`` with shapes ``(B, L, 6, 3)`` and ``(B, L, 6)``.
    Vectors that depend on the previous/next residue are marked invalid at the
    chain ends.
    """
    N, CA, Co = coords[..., 0, :], coords[..., 1, :], coords[..., 2, :]
    B, L = N.shape[:2]

    n_to_ca = CA - N
    ca_to_c = Co - CA

    # Shifted neighbors. next: residue i+1, prev: residue i-1.
    n_next = torch.cat([N[:, 1:], torch.zeros_like(N[:, :1])], dim=1)
    c_prev = torch.cat([torch.zeros_like(Co[:, :1]), Co[:, :-1]], dim=1)
    has_next = torch.zeros(B, L, dtype=torch.bool, device=coords.device)
    has_next[:, :-1] = True
    has_prev = torch.zeros(B, L, dtype=torch.bool, device=coords.device)
    has_prev[:, 1:] = True

    c_to_nnext = n_next - Co
    n_ca = -torch.cross(n_to_ca, ca_to_c, dim=-1)
    n_n = torch.cross(N - c_prev, n_to_ca, dim=-1)
    n_c = torch.cross(ca_to_c, c_to_nnext, dim=-1)

    vectors = torch.stack([n_to_ca, ca_to_c, c_to_nnext, n_ca, n_n, n_c], dim=-2)

    ones = torch.ones(B, L, dtype=torch.bool, device=coords.device)
    valid = torch.stack([ones, ones, has_next, ones, has_prev, has_next], dim=-1)
    return vectors, valid


def backbone_direction_loss(
    pred_coords: torch.Tensor,
    true_coords: torch.Tensor,
    mask: torch.Tensor,
    clamp: float = 20.0,
) -> torch.Tensor:
    """Algorithm 11. Pairwise dot-product MSE over six per-residue vectors."""
    B, L = pred_coords.shape[:2]
    v_pred, valid = _backbone_direction_vectors(pred_coords)
    v_true, _ = _backbone_direction_vectors(true_coords)

    v_pred = v_pred.reshape(B, L * 6, 3)
    v_true = v_true.reshape(B, L * 6, 3)

    d_pred = torch.bmm(v_pred, v_pred.transpose(1, 2))
    d_true = torch.bmm(v_true, v_true.transpose(1, 2))
    err = (d_pred - d_true).square().clamp_max(clamp)

    vec_mask = (valid & mask[:, :, None]).reshape(B, L * 6)
    pair_mask = vec_mask[:, None, :] & vec_mask[:, :, None]
    return _masked_mean(err, pair_mask)


def _normalize(x: torch.Tensor) -> torch.Tensor:
    return x / (x.norm(dim=-1, keepdim=True) + 1e-8)


def _direction_dot_features(coords: torch.Tensor) -> torch.Tensor:
    """Six pairwise dot products in [-1, 1], shape ``(B, L, L, 6)``.

    Built from three unit vectors per residue: ``Ca->C``, ``Ca->N`` and their
    normal. The six channels are the self dot products of each vector type plus
    the three cross combinations.
    """
    N, CA, Co = coords[..., 0, :], coords[..., 1, :], coords[..., 2, :]
    t1 = _normalize(Co - CA)
    t2 = _normalize(N - CA)
    t3 = _normalize(torch.cross(Co - CA, N - CA, dim=-1))

    def dot(a, b):
        return torch.einsum("bid,bjd->bij", a, b)

    feats = torch.stack(
        [
            dot(t1, t1),
            dot(t2, t2),
            dot(t3, t3),
            dot(t1, t2),
            dot(t1, t3),
            dot(t2, t3),
        ],
        dim=-1,
    )
    return feats.clamp(-1.0, 1.0)


def binned_direction_classification_loss(
    direction_logits: torch.Tensor,
    true_coords: torch.Tensor,
    mask: torch.Tensor,
    n_bins: int = C.VQVAE_DIRECTION_LOSS_BINS,
) -> torch.Tensor:
    """Cross-entropy over 16-way binned pairwise direction dot products.

    Args:
        direction_logits: ``(B, L, L, 6 * n_bins)`` from the decoder.
    """
    B, L = true_coords.shape[:2]
    feats = _direction_dot_features(true_coords)  # (B, L, L, 6)

    edges = torch.linspace(-1.0, 1.0, n_bins + 1, device=feats.device)[1:-1]
    targets = torch.bucketize(feats, edges)  # (B, L, L, 6) in {0..n_bins-1}

    logits = direction_logits.reshape(B, L, L, 6, n_bins)
    loss = F.cross_entropy(
        logits.reshape(-1, n_bins), targets.reshape(-1), reduction="none"
    ).reshape(B, L, L, 6)

    pair_mask = _pair_mask(mask)[..., None].expand_as(loss)
    return _masked_mean(loss, pair_mask)


def compute_cbeta(coords: torch.Tensor) -> torch.Tensor:
    """Infer Cbeta position from N, CA, C using Eq. 1."""
    N, CA, Co = coords[..., 0, :], coords[..., 1, :], coords[..., 2, :]
    n_to_ca = CA - N
    ca_to_c = Co - CA
    n = torch.cross(n_to_ca, ca_to_c, dim=-1)
    return _CB_A * n + _CB_B * n_to_ca + _CB_C * ca_to_c + CA


def binned_distance_classification_loss(
    distogram_logits: torch.Tensor,
    true_coords: torch.Tensor,
    mask: torch.Tensor,
    n_bins: int = 64,
    min_bin: float = 2.3125,
    max_bin: float = 21.6875,
) -> torch.Tensor:
    """Cross-entropy over 64-way binned pairwise Cbeta distances.

    Args:
        distogram_logits: ``(B, L, L, n_bins)`` from the decoder.
    """
    cb = compute_cbeta(true_coords)
    dists = torch.cdist(cb, cb)  # (B, L, L)

    edges = torch.linspace(min_bin, max_bin, n_bins - 1, device=cb.device)
    targets = torch.bucketize(dists, edges)  # {0..n_bins-1}

    loss = F.cross_entropy(
        distogram_logits.reshape(-1, n_bins),
        targets.reshape(-1),
        reduction="none",
    ).reshape(dists.shape)

    return _masked_mean(loss, _pair_mask(mask))


def inverse_folding_loss(
    inverse_folding_logits: torch.Tensor,
    true_aa: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Cross-entropy predicting amino-acid identity from decoder features.

    Args:
        inverse_folding_logits: ``(B, L, vocab)`` from the decoder.
        true_aa: ``(B, L)`` ground-truth amino-acid ids.
    """
    vocab = inverse_folding_logits.shape[-1]
    loss = F.cross_entropy(
        inverse_folding_logits.reshape(-1, vocab),
        true_aa.reshape(-1),
        reduction="none",
    ).reshape(true_aa.shape)
    return _masked_mean(loss, mask)


def structure_reconstruction_loss(
    decoder_out: dict,
    true_coords: torch.Tensor,
    mask: torch.Tensor,
    true_aa: torch.Tensor | None = None,
    weights: dict | None = None,
) -> dict:
    """Combine the structure reconstruction losses.

    By default only the two backbone reconstruction losses are active
    (distance + direction); these alone supervise backbone reconstruction. The
    auxiliary classification losses (binned direction/distance) and the inverse
    folding loss are off by default (weight 0.0) and can be re-enabled by
    passing ``weights``. A term is only computed if its weight is nonzero.

    Args:
        decoder_out: output dict of
            :meth:`ContinuousStructureDecoder.decode`.
        true_coords: ground-truth backbone coords ``(B, L, 3, 3)``.
        mask: valid-residue mask ``(B, L)``.
        true_aa: ground-truth amino-acid ids ``(B, L)`` (for inverse folding).
        weights: optional overrides for any of the loss weights.

    Returns:
        dict with each computed component and the weighted ``total``.
    """
    w = {
        "backbone_distance": 1.0,
        "backbone_direction": 1.0,
        # Auxiliary losses: convergence aids / representation shaping. The paper
        # calls the binned losses "immaterial to reconstruction". Off by default.
        "binned_direction": 0.0,
        "binned_distance": 0.0,
        "inverse_folding": 0.0,
    }
    if weights is not None:
        w.update(weights)

    pred_coords = decoder_out["bb_pred"]

    losses = {}
    if w["backbone_distance"]:
        losses["backbone_distance"] = backbone_distance_loss(
            pred_coords, true_coords, mask
        )
    if w["backbone_direction"]:
        losses["backbone_direction"] = backbone_direction_loss(
            pred_coords, true_coords, mask
        )
    if w["binned_direction"]:
        losses["binned_direction"] = binned_direction_classification_loss(
            decoder_out["direction_logits"], true_coords, mask
        )
    if w["binned_distance"]:
        losses["binned_distance"] = binned_distance_classification_loss(
            decoder_out["distogram_logits"], true_coords, mask
        )
    if w["inverse_folding"]:
        if true_aa is None or decoder_out.get("inverse_folding_logits") is None:
            raise ValueError(
                "inverse_folding weight is nonzero but true_aa or the "
                "inverse_folding head is missing."
            )
        losses["inverse_folding"] = inverse_folding_loss(
            decoder_out["inverse_folding_logits"], true_aa, mask
        )

    losses["total"] = sum(w[k] * v for k, v in losses.items())
    return losses
