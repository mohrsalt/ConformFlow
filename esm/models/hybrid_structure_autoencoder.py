"""Hybrid continuous structure autoencoder.

Combines a trainable continuous encoder with ESM3's frozen pretrained
``StructureTokenDecoder``. The discrete token-id embedding lookup at the
decoder input is replaced by a trainable ``Linear(latent_dim, d_model)`` that
projects the continuous per-residue latent into the embedding space the
pretrained trunk expects.

Trainable parameters
  * ``ContinuousStructureEncoder`` (geometric KNN encoder).
  * ``Linear(latent_dim, d_model)`` — the new "embedding layer" that replaces
    the pretrained decoder's discrete-token lookup.

Frozen parameters
  * Pretrained transformer trunk, structure projection head, pairwise head,
    pLDDT head, and the discrete embedding table (which is still used at
    decode time for the BOS / EOS / PAD rows so the trunk sees its expected
    sequence format).

Trunk input layout (per row in the batch)::

    pos:     0     1         2        ...   n_valid    n_valid+1   ...  L+1
    token:  BOS  proj(z_1)  proj(z_2) ... proj(z_n)      EOS       PAD  PAD
    mask:    T     T         T         ...    T            T        F    F

``n_valid`` = number of real (non-padded) residues in the row. EOS sits
immediately after the last valid content position (not at the end of the
padded sequence), matching the format the pretrained decoder was trained on.
"""

import torch
import torch.nn as nn

from esm.models.structure_autoencoder import ContinuousStructureEncoder
from esm.models.vqvae import CategoricalMixture, StructureTokenDecoder
from esm.utils.structure.predicted_aligned_error import (
    compute_predicted_aligned_error,
    compute_tm,
)


class HybridContinuousDecoder(nn.Module):
    """Wraps a frozen pretrained ``StructureTokenDecoder`` so that it can be
    driven by a continuous per-residue latent ``z`` of shape ``(B, L, M)``.

    The pretrained ``nn.Embedding`` lookup over discrete codes is replaced by
    a learnable ``Linear(M, d_model)``; BOS / EOS / PAD embeddings are read
    from the (frozen) pretrained embedding so the trunk sees a sequence in
    its native format.
    """

    def __init__(
        self,
        pretrained_decoder: StructureTokenDecoder,
        latent_dim: int,
        input_adapter: nn.Module | None = None,
    ):
        super().__init__()
        self.pretrained = pretrained_decoder
        for p in self.pretrained.parameters():
            p.requires_grad = False

        self.d_model = self.pretrained.decoder_channels
        # The trainable input projection — this is "the embedding layer" we
        # are training in place of the pretrained discrete lookup. Default
        # is a single Linear; callers can pass a richer module (e.g. an MLP)
        # via ``input_adapter`` for a bit more expressivity.
        self.latent_in_proj = (
            input_adapter if input_adapter is not None
            else nn.Linear(latent_dim, self.d_model)
        )

    def train(self, mode: bool = True):
        # Keep the frozen pretrained submodule in eval mode no matter what
        # mode is set on the parent. This is mostly cosmetic for a trunk
        # made of LayerNorm + attention (no dropout/BN), but it's the right
        # hygiene.
        super().train(mode)
        self.pretrained.eval()
        return self

    def _special_embed(self, name: str) -> torch.Tensor:
        idx = self.pretrained.special_tokens[name]
        return self.pretrained.embed.weight[idx]

    def decode(
        self,
        z: torch.Tensor,                              # (B, L, M)
        attention_mask: torch.Tensor | None = None,   # (B, L) bool, True = valid content
        sequence_id: torch.Tensor | None = None,
    ) -> dict:
        B, L, _ = z.shape
        device = z.device
        if attention_mask is None:
            attention_mask = torch.ones(B, L, dtype=torch.bool, device=device)
        attention_mask = attention_mask.bool()

        d = self.d_model
        L_full = L + 2  # BOS at position 0; per-row EOS slot at the end of content

        # Project the continuous latent and replace padded content positions
        # with the pretrained PAD embedding (so the trunk's view of padded
        # rows matches its training distribution).
        proj_z = self.latent_in_proj(z)                    # (B, L, d)
        pad_emb = self._special_embed("PAD").to(proj_z.dtype)
        bos_emb = self._special_embed("BOS").to(proj_z.dtype)
        eos_emb = self._special_embed("EOS").to(proj_z.dtype)

        content = torch.where(
            attention_mask.unsqueeze(-1),
            proj_z,
            pad_emb.view(1, 1, d).expand(B, L, d),
        )

        # Assemble [BOS, content, PAD] then drop in EOS per row.
        x = pad_emb.view(1, 1, d).expand(B, L_full, d).contiguous().clone()
        x[:, 0, :] = bos_emb
        x[:, 1 : L + 1, :] = content

        n_valid = attention_mask.sum(dim=1)                 # (B,)
        eos_pos = (1 + n_valid).clamp(max=L_full - 1)       # (B,)  position of EOS per row
        batch_idx = torch.arange(B, device=device)
        x[batch_idx, eos_pos] = eos_emb

        # Extended attention mask: positions 0..eos_pos are valid (BOS + content + EOS),
        # positions after that are PAD.
        arange = torch.arange(L_full, device=device)
        ext_mask = arange.unsqueeze(0) <= eos_pos.unsqueeze(1)   # (B, L_full)

        # sequence_id / chain_id: monomer training, so all zeros are fine.
        # (sequence_id in this codebase is for cross-row bin-packing or
        # distinguishing chains in a multimer, neither of which applies here.)
        ext_sequence_id = torch.zeros(B, L_full, dtype=torch.int64, device=device)
        ext_chain_id = torch.zeros(B, L_full, dtype=torch.int64, device=device)

        # Frozen trunk — gradient flows through, parameters do not update.
        x, _, _, _ = self.pretrained.decoder_stack.forward(
            x, affine=None, affine_mask=None,
            sequence_id=ext_sequence_id, chain_id=ext_chain_id,
        )

        # Frozen structure head: predicts per-residue backbone frames + coords.
        tensor7_full, bb_pred_full = self.pretrained.affine_output_projection(
            x, affine=None, affine_mask=torch.zeros_like(ext_mask),
        )

        # Slice back to content shape (B, L, ...). Positions 1..L line up with
        # the original content slots. For rows where n_valid < L some of these
        # are actually EOS/PAD outputs; the loss mask (= attention_mask) marks
        # them invalid so they don't contribute.
        bb_pred = bb_pred_full[:, 1 : L + 1]
        tensor7_affine = tensor7_full[:, 1 : L + 1]

        pairwise_full = self.pretrained.pairwise_classification_head(x)
        pairwise_logits = pairwise_full[:, 1 : L + 1, 1 : L + 1]
        distogram_logits, direction_logits, pae_logits = pairwise_logits.split(
            self.pretrained.pairwise_bins, dim=-1
        )

        plddt_logits = self.pretrained.plddt_head(x)[:, 1 : L + 1]
        plddt_value = CategoricalMixture(plddt_logits, bins=plddt_logits.shape[-1]).mean()

        pae = compute_predicted_aligned_error(
            pae_logits,
            aa_mask=attention_mask,
            sequence_id=sequence_id,
            max_bin=self.pretrained.max_pae_bin,
        )
        ptm = compute_tm(
            pae_logits,
            aa_mask=attention_mask,
            max_bin=self.pretrained.max_pae_bin,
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
            inverse_folding_logits=None,
            last_hidden=x[:, 1 : L + 1],
        )


class HybridStructureAutoencoder(nn.Module):
    """End-to-end: my continuous encoder + frozen pretrained ESM3 decoder.

    The encoder defaults below are deliberately smaller than the ESM3
    stage-1 reference (which is ``d_model=1024, n_heads=1, v_heads=128,
    n_layers=2``) to keep the model tractable for from-scratch training of
    just the encoder + the linear adapter.
    """

    def __init__(
        self,
        latent_dim: int,
        pretrained_decoder: StructureTokenDecoder,
        # Encoder defaults match the small from-scratch script. ESM3 reference
        # values (for the structure encoder) are noted in the comments below.
        encoder_d_model: int = 512,    # ESM3 reference: 1024
        encoder_n_heads: int = 1,      # ESM3 reference: 1
        encoder_v_heads: int = 64,     # ESM3 reference: 128
        encoder_n_layers: int = 2,     # ESM3 reference: 2
        knn: int = 16,                 # ESM3 reference: 16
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
        self.decoder = HybridContinuousDecoder(
            pretrained_decoder=pretrained_decoder,
            latent_dim=latent_dim,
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
