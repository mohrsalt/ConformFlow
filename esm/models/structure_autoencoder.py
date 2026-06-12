"""Continuous structure autoencoder.

This is a non-quantized variant of the ESM3 structure tokenizer
(`esm.models.vqvae`). The architecture follows the same design described in
Appendix A.1.7 of "Simulating 500 million years of evolution with a language
model" (https://doi.org/10.1101/2024.07.01.600583):

  * Encoder: a shallow stack of geometric-attention blocks that reasons over
    the KNN local neighborhood of each residue's backbone frame and emits a
    single embedding per residue (the query node).
  * Decoder: a stack of bidirectional transformer blocks that attends over the
    whole protein and regresses backbone frames / coordinates.

The only difference from the VQ-VAE is the latent space. Instead of quantizing
the per-residue embedding against a learned codebook (producing a discrete
token in {0..4095}), the encoder linearly projects to a continuous latent of
user-defined width ``M``, giving a latent tensor of shape ``(B, L, M)``. The
decoder consumes this continuous latent directly.

Input to the encoder is still backbone coordinates of shape ``(B, L, 3, 3)``
for the ``N, CA, C`` atoms.
"""

import torch
import torch.nn as nn

from esm.layers.regression_head import RegressionHead
from esm.layers.structure_proj import Dim6RotStructureHead
from esm.layers.transformer_stack import TransformerStack
from esm.models.vqvae import (
    CategoricalMixture,
    GeometricEncoderStack,
    PairwisePredictionHead,
    RelativePositionEmbedding,
    node_gather,
)
from esm.utils.constants import esm3 as C
from esm.utils.structure.affine3d import Affine3D, build_affine3d_from_coordinates
from esm.utils.misc import knn_graph
from esm.utils.structure.predicted_aligned_error import (
    compute_predicted_aligned_error,
    compute_tm,
)


class ContinuousStructureEncoder(nn.Module):
    """Geometric encoder that maps backbone coordinates to a continuous latent.

    Identical in spirit to :class:`esm.models.vqvae.StructureTokenEncoder`, but
    the codebook / quantization step is replaced by a linear projection to a
    continuous latent of width ``latent_dim`` (``M``).
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        v_heads: int,
        n_layers: int,
        latent_dim: int,
        knn: int = 16,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        # Fully-geometric encoder (self-attention replaced with geometric_mha).
        self.transformer = GeometricEncoderStack(d_model, n_heads, v_heads, n_layers)
        self.latent_proj = nn.Linear(d_model, latent_dim)
        self.relative_positional_embedding = RelativePositionEmbedding(
            32, d_model, init_std=0.02
        )
        self.knn = knn

    @staticmethod
    def find_knn_edges(
        coords,
        padding_mask,
        coord_mask,
        sequence_id: torch.Tensor | None = None,
        knn: int | None = None,
    ) -> tuple:
        assert knn is not None, "Must specify a non-null knn to find_knn_edges"
        coords = coords.clone()
        coords[~coord_mask] = 0

        if sequence_id is None:
            sequence_id = torch.zeros(
                (coords.shape[0], coords.shape[1]), device=coords.device
            ).long()

        with torch.no_grad(), torch.cuda.amp.autocast(enabled=False):  # type: ignore
            ca = coords[..., 1, :]
            edges, edge_mask = knn_graph(
                ca, coord_mask, padding_mask, sequence_id, no_knn=knn
            )

        return edges, edge_mask

    def encode_local_structure(
        self,
        coords: torch.Tensor,
        affine: Affine3D,
        attention_mask: torch.Tensor,
        sequence_id: torch.Tensor | None,
        affine_mask: torch.Tensor,
        residue_index: torch.Tensor | None = None,
    ):
        """Encode each residue's local KNN neighborhood into a single embedding.

        See :meth:`esm.models.vqvae.StructureTokenEncoder.encode_local_structure`
        for the step-by-step description; the logic here is identical.
        """
        assert coords.size(-1) == 3 and coords.size(-2) == 3, "need N, CA, C"
        with torch.no_grad():
            knn_edges, _ = self.find_knn_edges(
                coords,
                ~attention_mask,
                coord_mask=affine_mask,
                sequence_id=sequence_id,
                knn=self.knn,
            )
            B, L, E = knn_edges.shape

            affine_tensor = affine.tensor
            T_D = affine_tensor.size(-1)
            knn_affine_tensor = node_gather(affine_tensor, knn_edges)
            knn_affine_tensor = knn_affine_tensor.view(-1, E, T_D).contiguous()
            affine = Affine3D.from_tensor(knn_affine_tensor)
            knn_sequence_id = (
                node_gather(sequence_id.unsqueeze(-1), knn_edges).view(-1, E)
                if sequence_id is not None
                else torch.zeros(B * L, E, dtype=torch.int64, device=coords.device)
            )
            knn_affine_mask = node_gather(affine_mask.unsqueeze(-1), knn_edges).view(
                -1, E
            )
            knn_chain_id = torch.zeros(
                B * L, E, dtype=torch.int64, device=coords.device
            )

            if residue_index is None:
                res_idxs = knn_edges.view(-1, E)
            else:
                res_idxs = node_gather(residue_index.unsqueeze(-1), knn_edges).view(
                    -1, E
                )

        z = self.relative_positional_embedding(res_idxs[:, 0], res_idxs)

        z, _, _, _ = self.transformer.forward(
            x=z,
            sequence_id=knn_sequence_id,
            affine=affine,
            affine_mask=knn_affine_mask,
            chain_id=knn_chain_id,
        )

        # Take the query-node embedding (the residue itself, always neighbor 0).
        z = z.view(B, L, E, -1)
        z = z[:, :, 0, :]

        return z

    def encode(
        self,
        coords: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        sequence_id: torch.Tensor | None = None,
        residue_index: torch.Tensor | None = None,
    ):
        """Encode backbone coordinates ``(B, L, 3, 3)`` into latents ``(B, L, M)``.

        Returns ``(z, affine_mask)`` where ``z`` is the continuous latent and
        ``affine_mask`` marks residues with valid backbone frames.
        """
        coords = coords[..., :3, :]
        affine, affine_mask = build_affine3d_from_coordinates(coords=coords)

        if attention_mask is None:
            attention_mask = torch.ones_like(affine_mask, dtype=torch.bool)
        attention_mask = attention_mask.bool()

        if sequence_id is None:
            sequence_id = torch.zeros_like(affine_mask, dtype=torch.int64)

        z = self.encode_local_structure(
            coords=coords,
            affine=affine,
            attention_mask=attention_mask,
            sequence_id=sequence_id,
            affine_mask=affine_mask,
            residue_index=residue_index,
        )

        z = z.masked_fill(~affine_mask.unsqueeze(2), 0)
        z = self.latent_proj(z)
        z = z.masked_fill(~affine_mask.unsqueeze(2), 0)

        return z, affine_mask


class ContinuousStructureDecoder(nn.Module):
    """Transformer decoder that reconstructs structure from a continuous latent.

    Mirrors :class:`esm.models.vqvae.StructureTokenDecoder`, but the input is a
    continuous latent ``(B, L, M)`` (linearly projected up to ``d_model``)
    rather than discrete token ids embedded through a lookup table. The special
    tokens (BOS/EOS/PAD/MASK) are therefore not used.

    Optional sequence conditioning (used by stage-2 all-atom decoding in the
    paper) is supported via ``aa_vocab_size``: amino-acid embeddings are summed
    with the projected latent at the decoder input.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_layers: int,
        latent_dim: int,
        aa_vocab_size: int | None = None,
    ):
        super().__init__()
        self.decoder_channels = d_model
        self.latent_dim = latent_dim

        self.max_pae_bin = C.VQVAE_MAX_PAE_BIN

        self.latent_in_proj = nn.Linear(latent_dim, d_model)
        self.aa_embed = (
            nn.Embedding(aa_vocab_size, d_model) if aa_vocab_size is not None else None
        )

        self.decoder_stack = TransformerStack(
            d_model, n_heads, 1, n_layers, scale_residue=False, n_layers_geom=0
        )

        self.affine_output_projection = Dim6RotStructureHead(
            self.decoder_channels, 10, predict_torsion_angles=False
        )

        direction_loss_bins = C.VQVAE_DIRECTION_LOSS_BINS
        pae_bins = C.VQVAE_PAE_BINS
        self.pairwise_bins = [
            64,  # distogram
            direction_loss_bins * 6,  # direction bins
            pae_bins,  # predicted aligned error
        ]
        self.pairwise_classification_head = PairwisePredictionHead(
            self.decoder_channels,
            downproject_dim=128,
            hidden_dim=128,
            n_bins=sum(self.pairwise_bins),
            bias=False,
        )

        plddt_bins = C.VQVAE_PLDDT_BINS
        self.plddt_head = RegressionHead(self.decoder_channels, plddt_bins)

        # Inverse-folding auxiliary head: regress amino-acid identity from the
        # decoder's final-layer representations.
        self.inverse_folding_head = (
            RegressionHead(self.decoder_channels, aa_vocab_size)
            if aa_vocab_size is not None
            else None
        )

    def decode(
        self,
        z: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        sequence_id: torch.Tensor | None = None,
        aa_ids: torch.Tensor | None = None,
    ):
        """Decode a continuous latent ``(B, L, M)`` back to structure.

        Args:
            z: continuous latent, shape ``(B, L, M)``.
            attention_mask: bool mask of valid residues, shape ``(B, L)``.
            sequence_id: per-residue sequence id for bin-packing, ``(B, L)``.
            aa_ids: optional amino-acid ids for sequence conditioning, ``(B, L)``.
        """
        B, L, _ = z.shape
        if attention_mask is None:
            attention_mask = torch.ones(B, L, dtype=torch.bool, device=z.device)
        attention_mask = attention_mask.bool()
        if sequence_id is None:
            sequence_id = torch.zeros(B, L, dtype=torch.int64, device=z.device)
        chain_id = torch.zeros(B, L, dtype=torch.int64, device=z.device)

        x = self.latent_in_proj(z)
        if self.aa_embed is not None and aa_ids is not None:
            x = x + self.aa_embed(aa_ids)
        x = x.masked_fill(~attention_mask.unsqueeze(-1), 0)

        # NOTE: like the VQ-VAE decoder, attention masking here relies on
        # sequence_id for bin-packing rather than the attention_mask directly.
        x, _, _, _ = self.decoder_stack.forward(
            x, affine=None, affine_mask=None, sequence_id=sequence_id, chain_id=chain_id
        )

        tensor7_affine, bb_pred = self.affine_output_projection(
            x, affine=None, affine_mask=torch.zeros_like(attention_mask)
        )

        pairwise_logits = self.pairwise_classification_head(x)
        distogram_logits, direction_logits, pae_logits = pairwise_logits.split(
            self.pairwise_bins, dim=-1
        )

        pae = compute_predicted_aligned_error(
            pae_logits,
            aa_mask=attention_mask,
            sequence_id=sequence_id,
            max_bin=self.max_pae_bin,
        )
        ptm = compute_tm(
            pae_logits,
            aa_mask=attention_mask,
            max_bin=self.max_pae_bin,
        )

        plddt_logits = self.plddt_head(x)
        plddt_value = CategoricalMixture(
            plddt_logits, bins=plddt_logits.shape[-1]
        ).mean()

        inverse_folding_logits = (
            self.inverse_folding_head(x)
            if self.inverse_folding_head is not None
            else None
        )

        return dict(
            tensor7_affine=tensor7_affine,
            bb_pred=bb_pred,
            plddt=plddt_value,
            plddt_logits=plddt_logits,
            ptm=ptm,
            predicted_aligned_error=pae,
            distogram_logits=distogram_logits,
            direction_logits=direction_logits,
            pae_logits=pae_logits,
            inverse_folding_logits=inverse_folding_logits,
            last_hidden=x,
        )


class StructureAutoencoder(nn.Module):
    """Convenience wrapper bundling the continuous encoder and decoder."""

    def __init__(
        self,
        latent_dim: int,
        encoder_d_model: int = 1024,
        encoder_n_heads: int = 1,
        encoder_v_heads: int = 128,
        encoder_n_layers: int = 2,
        decoder_d_model: int = 1024,
        decoder_n_heads: int = 16,
        decoder_n_layers: int = 8,
        aa_vocab_size: int | None = None,
        knn: int = 16,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = ContinuousStructureEncoder(
            d_model=encoder_d_model,
            n_heads=encoder_n_heads,
            v_heads=encoder_v_heads,
            n_layers=encoder_n_layers,
            latent_dim=latent_dim,
            knn=knn,
        )
        self.decoder = ContinuousStructureDecoder(
            d_model=decoder_d_model,
            n_heads=decoder_n_heads,
            n_layers=decoder_n_layers,
            latent_dim=latent_dim,
            aa_vocab_size=aa_vocab_size,
        )

    def forward(
        self,
        coords: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        sequence_id: torch.Tensor | None = None,
        residue_index: torch.Tensor | None = None,
        aa_ids: torch.Tensor | None = None,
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
            z,
            attention_mask=attention_mask,
            sequence_id=sequence_id,
            aa_ids=aa_ids,
        )
        out["latent"] = z
        out["affine_mask"] = affine_mask
        return out
