"""Frozen-both continuous structure autoencoder (a deep linear probe).

Both the ESM3 structure encoder and decoder are loaded pretrained and kept
**frozen**. Two small trainable adapters bridge them with a continuous
per-residue latent of width ``latent_dim`` (M):

  * **Encoder adapter** — replaces the pretrained encoder's pre-VQ projection
    + codebook. Takes the encoder's last-layer hidden state (``d_model`` of
    the pretrained encoder, 1024 for ESM3 v0) and projects it to ``M``.

  * **Decoder adapter** — replaces the pretrained decoder's discrete-token
    ``nn.Embedding`` lookup. Takes the continuous M-dim latent and projects
    it to the decoder's input width (1280 for ESM3 v0).

Both adapters default to a small MLP (``Linear → GELU → LayerNorm → Linear``)
with a configurable hidden dim. Set hidden = 0 (or pass your own ``nn.Linear``)
to drop back to a single linear layer.

Trainable parameters
  * Encoder adapter (~1024·hidden + hidden·M).
  * Decoder adapter (~M·hidden + hidden·1280) — reuses
    :class:`HybridContinuousDecoder` with the MLP plugged in.

Frozen parameters
  * Pretrained encoder geometric blocks + relative positional embedding
    (~tens of M params).
  * Pretrained decoder trunk + all output heads (~600M params for the
    released v0).
"""

import torch
import torch.nn as nn

from esm.models.hybrid_structure_autoencoder import HybridContinuousDecoder
from esm.models.vqvae import StructureTokenDecoder, StructureTokenEncoder
from esm.utils.structure.affine3d import build_affine3d_from_coordinates


def _build_adapter(in_dim: int, out_dim: int, hidden: int = 256) -> nn.Module:
    """Small MLP adapter: Linear → GELU → LayerNorm → Linear.

    If ``hidden <= 0``, falls back to a single Linear layer.
    """
    if hidden <= 0:
        return nn.Linear(in_dim, out_dim)
    return nn.Sequential(
        nn.Linear(in_dim, hidden),
        nn.GELU(),
        nn.LayerNorm(hidden),
        nn.Linear(hidden, out_dim),
    )


class FrozenEncoderWithAdapter(nn.Module):
    """Frozen pretrained ``StructureTokenEncoder`` + a trainable output adapter.

    Runs the pretrained encoder's 2-layer geometric transformer (frozen),
    takes its per-residue ``d_model``-dim hidden state — skipping the
    pre-VQ projection and codebook entirely — and projects it to a
    continuous ``M``-dim latent via the trainable adapter.
    """

    def __init__(
        self,
        pretrained_encoder: StructureTokenEncoder,
        latent_dim: int,
        adapter_hidden: int = 256,
    ):
        super().__init__()
        self.pretrained = pretrained_encoder
        for p in self.pretrained.parameters():
            p.requires_grad = False

        # d_model of the pretrained encoder (1024 for ESM3 v0)
        d_model = self.pretrained.pre_vq_proj.in_features
        self.adapter = _build_adapter(d_model, latent_dim, hidden=adapter_hidden)

    def train(self, mode: bool = True):
        super().train(mode)
        self.pretrained.eval()
        return self

    def encode(
        self,
        coords: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        sequence_id: torch.Tensor | None = None,
        residue_index: torch.Tensor | None = None,
    ):
        """Mirrors ``StructureTokenEncoder.encode`` but skips the pre-VQ
        projection and codebook; runs the trainable adapter instead.
        Returns ``(z, affine_mask)`` with ``z`` of shape ``(B, L, M)``.
        """
        coords = coords[..., :3, :]
        affine, affine_mask = build_affine3d_from_coordinates(coords=coords)

        if attention_mask is None:
            attention_mask = torch.ones_like(affine_mask, dtype=torch.bool)
        attention_mask = attention_mask.bool()
        if sequence_id is None:
            sequence_id = torch.zeros_like(affine_mask, dtype=torch.int64)

        # Frozen geometric encoder over local KNN neighborhoods
        h = self.pretrained.encode_local_structure(
            coords=coords,
            affine=affine,
            attention_mask=attention_mask,
            sequence_id=sequence_id,
            affine_mask=affine_mask,
            residue_index=residue_index,
        )
        h = h.masked_fill(~affine_mask.unsqueeze(2), 0)

        z = self.adapter(h)                              # (B, L, M)
        z = z.masked_fill(~affine_mask.unsqueeze(2), 0)
        return z, affine_mask


class FrozenBothAutoencoder(nn.Module):
    """Frozen ESM3 encoder + frozen ESM3 decoder + two trainable adapters."""

    def __init__(
        self,
        latent_dim: int,
        pretrained_encoder: StructureTokenEncoder,
        pretrained_decoder: StructureTokenDecoder,
        encoder_adapter_hidden: int = 256,
        decoder_adapter_hidden: int = 256,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = FrozenEncoderWithAdapter(
            pretrained_encoder=pretrained_encoder,
            latent_dim=latent_dim,
            adapter_hidden=encoder_adapter_hidden,
        )
        # Build a trainable adapter for the decoder side and plug it into
        # HybridContinuousDecoder in place of its default Linear.
        d_model_decoder = pretrained_decoder.decoder_channels
        decoder_adapter = _build_adapter(
            latent_dim, d_model_decoder, hidden=decoder_adapter_hidden
        )
        self.decoder = HybridContinuousDecoder(
            pretrained_decoder=pretrained_decoder,
            latent_dim=latent_dim,
            input_adapter=decoder_adapter,
        )

    def forward(
        self,
        coords: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        sequence_id: torch.Tensor | None = None,
        residue_index: torch.Tensor | None = None,
    ):
        z, affine_mask = self.encoder.encode(
            coords,
            attention_mask=attention_mask,
            sequence_id=sequence_id,
            residue_index=residue_index,
        )
        if attention_mask is None:
            attention_mask = affine_mask
        out = self.decoder.decode(
            z, attention_mask=attention_mask, sequence_id=sequence_id,
        )
        out["latent"] = z
        out["affine_mask"] = affine_mask
        return out
