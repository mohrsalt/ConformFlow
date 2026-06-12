"""
ConformFlow architecture and Lightning modules.

Single self-contained module exposing the three classes the rest of the
codebase imports:

  * ``ProteinRealNVP`` -- the sequence-conditioned affine RealNVP flow,
    built from dual-stream Transformer coupling networks.
  * ``ConformFlowAutoencoder`` -- Lightning wrapper around the
    frozen-both ESM3 structure autoencoder (frozen pretrained encoder
    + decoder, trainable adapter MLPs to a continuous M-dim latent).
  * ``ConformFlowLatentNF`` -- Lightning wrapper around the
    ``ProteinRealNVP`` flow, trained by exact maximum likelihood on
    precomputed latents.

Each Lightning module's ``training_step`` consumes a clean batch dict:

  ConformFlowAutoencoder : ``{"coords": (B, L, 3, 3), "seq": (B, L)}``
  ConformFlowLatentNF    : ``{"latent": (B, L, M),    "seq": (B, L)}``

Padded residues use ``PAD_TOKEN = 20``.

External deps for the AE module:
  - ``esm`` package (FrozenBothAutoencoder model + the four Stage-1
    reconstruction losses).
For the NF module:
  - ``custom_rotary.RotaryEmbedding`` (rotary positional embeddings).
"""

from __future__ import annotations

import functools
import math

import einops
import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from custom_rotary import RotaryEmbedding


# ──────────────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────────────

PAD_TOKEN: int   = 20    # AA index 20 is reserved for padding
N_AA_TOKENS: int = 21    # 0..19 amino acids + PAD


# ════════════════════════════════════════════════════════════════════════════
#                                                                            #
#  Part 1: ProteinRealNVP flow architecture                                  #
#                                                                            #
# ════════════════════════════════════════════════════════════════════════════

def RegressionHead(d_model: int, output_dim: int,
                   hidden_dim: int | None = None) -> nn.Sequential:
    hidden_dim = hidden_dim or d_model
    return nn.Sequential(
        nn.Linear(d_model, hidden_dim), nn.GELU(),
        nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, output_dim),
    )


class SwiGLU(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        x1, x2 = x.chunk(2, dim=-1)
        return F.silu(x1) * x2


def _swiglu_hidden(expansion_ratio: float, d_model: int) -> int:
    return int(((expansion_ratio * d_model) + 255) // 256 * 256)


def swiglu_ln_ffn(d_model: int, expansion_ratio: float, bias: bool) -> nn.Sequential:
    h = _swiglu_hidden(expansion_ratio, d_model)
    return nn.Sequential(
        nn.LayerNorm(d_model), nn.Linear(d_model, h * 2, bias=bias),
        SwiGLU(), nn.Linear(h, d_model, bias=bias),
    )


def gelu_ln_ffn(d_model: int, expansion_ratio: float, bias: bool) -> nn.Sequential:
    h = int(expansion_ratio * d_model)
    return nn.Sequential(
        nn.LayerNorm(d_model), nn.Linear(d_model, h, bias=bias),
        nn.GELU(), nn.Linear(h, d_model, bias=bias),
    )


# Dual-stream attention -------------------------------------------------------

class MultiHeadAttention(nn.Module):
    """Dual-stream MHA: a sequence-embedding stream and a structure stream
    interact through joint attention, with a per-coupling-layer mask that
    blocks active residues from attending to each other (so the Jacobian
    of the surrounding coupling layer stays triangular).
    """

    def __init__(self, d_model: int, n_heads: int,
                 bias: bool = False, qk_layernorm: bool = True) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head  = d_model // n_heads

        self.layernorm_qkv_seq   = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, d_model * 3, bias=bias))
        self.layernorm_qkv_struc = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, d_model * 3, bias=bias))
        self.out_proj_seq        = nn.Linear(d_model, d_model, bias=bias)
        self.out_proj_struc      = nn.Linear(d_model, d_model, bias=bias)

        self.q_ln_seq   = nn.LayerNorm(d_model, bias=bias) if qk_layernorm else nn.Identity()
        self.k_ln_seq   = nn.LayerNorm(d_model, bias=bias) if qk_layernorm else nn.Identity()
        self.q_ln_struc = nn.LayerNorm(d_model, bias=bias) if qk_layernorm else nn.Identity()
        self.k_ln_struc = nn.LayerNorm(d_model, bias=bias) if qk_layernorm else nn.Identity()

        self.rotary_seq   = RotaryEmbedding(d_model // n_heads)
        self.rotary_struc = RotaryEmbedding(d_model // n_heads)

    @staticmethod
    def build_coupling_mask(active_mask: Tensor, pad_mask: Tensor) -> Tensor:
        blocked = torch.cat([pad_mask, pad_mask | active_mask], dim=-1)
        bias = torch.zeros(blocked.shape[0], 1, 1, blocked.shape[1],
                           dtype=torch.float, device=active_mask.device)
        bias.masked_fill_(blocked.unsqueeze(1).unsqueeze(2), float("-inf"))
        return bias

    def _apply_rotary(self, q: Tensor, k: Tensor, use_struc: bool) -> tuple[Tensor, Tensor]:
        q = q.unflatten(-1, (self.n_heads, self.d_head))
        k = k.unflatten(-1, (self.n_heads, self.d_head))
        rope = self.rotary_struc if use_struc else self.rotary_seq
        q, k = rope(q, k)
        return q.flatten(-2, -1), k.flatten(-2, -1)

    def forward(self, x_seq: Tensor, x_struc: Tensor,
                active_mask: Tensor, pad_mask: Tensor) -> tuple[Tensor, Tensor]:
        N = x_seq.shape[1]

        q_s, k_s, v_s = self.layernorm_qkv_seq(x_seq).chunk(3, dim=-1)
        q_s = self.q_ln_seq(q_s).to(q_s.dtype)
        k_s = self.k_ln_seq(k_s).to(k_s.dtype)
        q_s, k_s = self._apply_rotary(q_s, k_s, use_struc=False)

        q_t, k_t, v_t = self.layernorm_qkv_struc(x_struc).chunk(3, dim=-1)
        q_t = self.q_ln_struc(q_t).to(q_t.dtype)
        k_t = self.k_ln_struc(k_t).to(k_t.dtype)
        q_t, k_t = self._apply_rotary(q_t, k_t, use_struc=True)

        reshaper = functools.partial(
            einops.rearrange, pattern="b s (h d) -> b h s d", h=self.n_heads)
        q, k, v = map(reshaper, (
            torch.cat([q_s, q_t], dim=1),
            torch.cat([k_s, k_t], dim=1),
            torch.cat([v_s, v_t], dim=1),
        ))
        attn_bias = self.build_coupling_mask(active_mask, pad_mask)
        ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
        ctx = einops.rearrange(ctx, "b h s d -> b s (h d)")
        return self.out_proj_seq(ctx[:, :N]), self.out_proj_struc(ctx[:, N:])


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, bias: bool = False,
                 qk_layernorm: bool = True, ffn_type: str = "swiglu",
                 expansion_ratio: float = 4.0, scaling_factor: int = 1) -> None:
        super().__init__()
        self.attn           = MultiHeadAttention(d_model, n_heads, bias, qk_layernorm)
        self.scaling_factor = scaling_factor
        ffn = swiglu_ln_ffn if ffn_type == "swiglu" else gelu_ln_ffn
        self.ffn_seq   = ffn(d_model, expansion_ratio, bias)
        self.ffn_struc = ffn(d_model, expansion_ratio, bias)

    def forward(self, x_seq: Tensor, x_struc: Tensor,
                active_mask: Tensor, pad_mask: Tensor) -> tuple[Tensor, Tensor]:
        r_seq, r_struc = self.attn(x_seq, x_struc, active_mask, pad_mask)
        x_seq   = x_seq   + r_seq   / self.scaling_factor
        x_struc = x_struc + r_struc / self.scaling_factor
        x_seq   = x_seq   + self.ffn_seq(x_seq)     / self.scaling_factor
        x_struc = x_struc + self.ffn_struc(x_struc) / self.scaling_factor
        return x_seq, x_struc


class TransformerStack(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_layers: int = 6,
                 bias: bool = False, qk_layernorm: bool = True) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, bias, qk_layernorm)
             for _ in range(n_layers)]
        )
        self.norm = nn.LayerNorm(d_model, bias=False)

    def forward(self, x_seq: Tensor, x_struc: Tensor,
                active_mask: Tensor, pad_mask: Tensor) -> Tensor:
        for block in self.blocks:
            x_seq, x_struc = block(x_seq, x_struc, active_mask, pad_mask)
        return self.norm(x_struc)


class CouplingTransformer(nn.Module):
    """Predicts per-residue (log_scale, shift) for the active residues."""

    def __init__(self, d_model: int, n_heads: int, n_layers: int,
                 coord_dim: int, seq_embed: nn.Embedding,
                 bias: bool = False, qk_layernorm: bool = True) -> None:
        super().__init__()
        self.coord_dim   = coord_dim
        self.transformer = TransformerStack(d_model, n_heads, n_layers, bias, qk_layernorm)
        self.seq_embed   = seq_embed
        self.struc_embed = nn.Sequential(
            nn.Linear(coord_dim, d_model, bias=bias),
            nn.GELU(),
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model, bias=bias),
        )
        self.out_head = RegressionHead(d_model, coord_dim * 2)
        nn.init.zeros_(self.out_head[-1].weight)
        nn.init.zeros_(self.out_head[-1].bias)

    def forward(self, seq: Tensor, coords: Tensor,
                active_mask: Tensor, pad_mask: Tensor) -> tuple[Tensor, Tensor]:
        frozen_coords = coords * (~active_mask).unsqueeze(-1).float()
        x_seq   = self.seq_embed(seq.clamp(0, N_AA_TOKENS - 1))
        x_struc = self.struc_embed(frozen_coords)
        out     = self.transformer(x_seq, x_struc, active_mask, pad_mask)
        params    = self.out_head(out)
        log_scale = params[..., :self.coord_dim]
        shift     = params[..., self.coord_dim:]
        return log_scale, shift


class CouplingLayer(nn.Module):
    """One affine coupling layer. ``mask_type`` selects which residues are
    active (transformed) vs. frozen (passed through).
    """

    def __init__(self, mask_type: str, coord_dim: int, d_model: int,
                 n_heads: int, n_layers: int,
                 seq_embed: nn.Embedding) -> None:
        super().__init__()
        self.mask_type = mask_type
        self.register_buffer("_dev", torch.zeros(0))
        self.net = CouplingTransformer(d_model, n_heads, n_layers, coord_dim, seq_embed)

    def _mask(self, n: int) -> Tensor:
        idx = torch.arange(n, device=self._dev.device)
        if self.mask_type == "alt_odd":  return (idx % 2) == 1
        if self.mask_type == "alt_even": return (idx % 2) == 0
        if self.mask_type == "half_lo":  return idx < (n + 1) // 2
        return idx >= (n + 1) // 2      # half_hi

    def _params(self, x: Tensor, seq: Tensor, pad_mask: Tensor) -> tuple[Tensor, Tensor]:
        act = self._mask(x.shape[1]).unsqueeze(0).expand(x.shape[0], -1)
        return self.net(seq, x, act, pad_mask)

    def forward(self, x: Tensor, seq: Tensor, pad_mask: Tensor) -> tuple[Tensor, Tensor]:
        log_s, t = self._params(x, seq, pad_mask)
        act = self._mask(x.shape[1]).unsqueeze(0).unsqueeze(-1)
        y = torch.where(act.expand_as(x), x * log_s.exp() + t, x)
        valid_active = act.float() * (~pad_mask).float().unsqueeze(-1)
        log_det = (log_s * valid_active).sum(dim=(-1, -2))
        return y, log_det

    def inverse(self, y: Tensor, seq: Tensor, pad_mask: Tensor) -> Tensor:
        log_s, t = self._params(y, seq, pad_mask)
        act = self._mask(y.shape[1]).unsqueeze(0).unsqueeze(-1)
        return torch.where(act.expand_as(y), (y - t) * (-log_s).exp(), y)


class BigBlock(nn.Module):
    """One big block = two affine coupling layers alternating along the
    residue axis (alt-odd then alt-even), so each residue latent is
    updated exactly once and has conditioned on every other residue.
    """

    def __init__(self, n_res: int, coord_dim: int, d_model: int,
                 n_heads: int, n_layers: int,
                 seq_embed: nn.Embedding) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [CouplingLayer(mt, coord_dim, d_model, n_heads, n_layers, seq_embed)
             for mt in ["alt_odd", "alt_even"]]
        )

    def forward(self, x: Tensor, seq: Tensor, pad_mask: Tensor) -> tuple[Tensor, Tensor]:
        log_det = x.new_zeros(x.shape[0])
        for layer in self.layers:
            x, ld = layer(x, seq, pad_mask)
            log_det = log_det + ld
        return x, log_det

    def inverse(self, y: Tensor, seq: Tensor, pad_mask: Tensor) -> Tensor:
        for layer in reversed(self.layers):
            y = layer.inverse(y, seq, pad_mask)
        return y


class ProteinRealNVP(nn.Module):
    """Sequence-conditioned affine RealNVP over per-residue latents.

    Data direction (``forward``): ``y -> z`` with Gaussian base
    distribution; used for exact log-likelihood evaluation.
    Generation direction (``inverse`` / ``sample``): ``z -> y``.
    """

    def __init__(self, n_res: int, coord_dim: int, d_model: int = 128,
                 n_heads: int = 4, n_big_blocks: int = 4, n_layers: int = 2) -> None:
        super().__init__()
        self.coord_dim = coord_dim
        # Shared amino-acid embedding across all coupling layers
        # (sequence identity does not change between layers).
        self.seq_embed = nn.Embedding(N_AA_TOKENS, d_model, padding_idx=PAD_TOKEN)
        self.blocks = nn.ModuleList(
            [BigBlock(n_res, coord_dim, d_model, n_heads, n_layers, self.seq_embed)
             for _ in range(n_big_blocks)]
        )

    def forward(self, x: Tensor, seq: Tensor, pad_mask: Tensor) -> tuple[Tensor, Tensor]:
        log_det = x.new_zeros(x.shape[0])
        for block in self.blocks:
            x, ld = block(x, seq, pad_mask)
            log_det = log_det + ld
        return x, log_det

    def log_prob(self, x: Tensor, seq: Tensor, pad_mask: Tensor) -> Tensor:
        z, log_det = self.forward(x, seq, pad_mask)
        valid  = (~pad_mask).float()
        n_dims = valid.sum(-1) * self.coord_dim
        log_pz = (
            -0.5 * (z ** 2 * valid.unsqueeze(-1)).sum(dim=(-1, -2))
            - 0.5 * n_dims * math.log(2 * math.pi)
        )
        return log_pz + log_det

    def inverse(self, z: Tensor, seq: Tensor, pad_mask: Tensor) -> Tensor:
        for block in reversed(self.blocks):
            z = block.inverse(z, seq, pad_mask)
        return z

    @torch.no_grad()
    def sample(self, seq: Tensor, pad_mask: Tensor) -> Tensor:
        B, N = seq.shape
        z = torch.randn(B, N, self.coord_dim, device=seq.device)
        z = z * (~pad_mask).float().unsqueeze(-1)
        return self.inverse(z, seq, pad_mask)


# ════════════════════════════════════════════════════════════════════════════
#                                                                            #
#  Part 2: ConformFlowAutoencoder Lightning module                           #
#  (frozen-both ESM3 autoencoder; trains only the adapter MLPs)              #
#                                                                            #
# ════════════════════════════════════════════════════════════════════════════

def _kabsch_rmsd(coords_pred: Tensor, coords_ref: Tensor, pad_mask: Tensor) -> Tensor:
    """Batched Kabsch RMSD on padded coordinates; returns mean RMSD over batch."""
    valid = (~pad_mask).float().unsqueeze(-1)
    n_v   = valid.sum(1).clamp(min=1)
    com_pred = (coords_pred * valid).sum(1, keepdim=True) / n_v.unsqueeze(1)
    com_ref  = (coords_ref  * valid).sum(1, keepdim=True) / n_v.unsqueeze(1)
    P = (coords_pred - com_pred) * valid
    Q = (coords_ref  - com_ref ) * valid
    H = torch.bmm(P.transpose(1, 2), Q)
    U, _, Vt = torch.linalg.svd(H.float())
    U, Vt = U.to(H.dtype), Vt.to(H.dtype)
    V = Vt.transpose(1, 2)
    d = torch.linalg.det(torch.bmm(V, U.transpose(1, 2)).float()).sign().to(H.dtype)
    flip = torch.ones(P.shape[0], 3, device=P.device, dtype=P.dtype)
    flip[:, 2] = d
    R         = torch.bmm(V * flip.unsqueeze(1), U.transpose(1, 2))
    P_aligned = torch.bmm(P, R.transpose(1, 2))
    diff      = (P_aligned - Q).pow(2).sum(-1)
    rmsd      = (diff * (~pad_mask).float()).sum(1).div(n_v.squeeze(1)).sqrt()
    return rmsd.mean()


class ConformFlowAutoencoder(pl.LightningModule):
    """Frozen-both ESM3 structure autoencoder with trainable adapters.

    Architecture
    ------------
    The pretrained ESM3 structure encoder (per-residue features in
    R^1280) and decoder are both kept frozen. Two small adapter MLPs
    bridge them through a continuous per-residue latent of width M:

        encoder_adapter  : R^1280 -> R^M
        decoder_adapter  : R^M    -> R^1280

    Loss
    ----
    The four geometric Stage-1 reconstruction losses from the ESM3 paper
    (backbone distance, backbone direction, binned distance, binned
    direction), as implemented in ``esm.models.structure_autoencoder_losses``.

    Batch format
    ------------
    ``training_step`` expects ``{"coords": (B, L, 3, 3) in Å,
    "seq": (B, L) AA indices}``. Padded residues carry ``seq == 20``.
    """

    def __init__(
        self,
        latent_dim:             int   = 4,
        encoder_adapter_hidden: int   = 256,
        decoder_adapter_hidden: int   = 256,
        w_backbone_distance:    float = 1.0,
        w_backbone_direction:   float = 1.0,
        w_binned_distance:      float = 1.0,
        w_binned_direction:     float = 1.0,
        lr:                     float = 1e-4,
        weight_decay:           float = 1e-4,
        warmup_steps:           int   = 500,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()

        # Lazy imports keep `from conformflow import ProteinRealNVP` cheap
        # (no ESM3 download) when only the NF half is needed.
        from esm.models.frozen_both_autoencoder import FrozenBothAutoencoder
        from esm.pretrained import (
            ESM3_structure_decoder_v0, ESM3_structure_encoder_v0,
        )

        pretrained_encoder = ESM3_structure_encoder_v0(device="cpu")
        pretrained_decoder = ESM3_structure_decoder_v0(device="cpu")
        self.model = FrozenBothAutoencoder(
            latent_dim=latent_dim,
            pretrained_encoder=pretrained_encoder,
            pretrained_decoder=pretrained_decoder,
            encoder_adapter_hidden=encoder_adapter_hidden,
            decoder_adapter_hidden=decoder_adapter_hidden,
        )

    def _compute_loss(self, coords: Tensor, seq: Tensor, prefix: str) -> Tensor:
        from esm.models.structure_autoencoder_losses import structure_reconstruction_loss

        pad_mask = seq == PAD_TOKEN
        mask     = ~pad_mask

        # nm -> Å auto-detect
        if coords.shape[1] > 5:
            ca = coords[:, :, 1, :]
            mean_bond = torch.norm(ca[:, 1:5] - ca[:, :4], dim=-1).mean()
            if mean_bond < 1.0:
                coords = coords * 10.0

        out = self.model(coords, attention_mask=mask)

        losses = structure_reconstruction_loss(
            out, coords, mask,
            weights={
                "backbone_distance":  self.hparams.w_backbone_distance,
                "backbone_direction": self.hparams.w_backbone_direction,
                "binned_distance":    self.hparams.w_binned_distance,
                "binned_direction":   self.hparams.w_binned_direction,
            },
        )
        with torch.no_grad():
            ca_rmsd = _kabsch_rmsd(
                out["bb_pred"][:, :, 1, :], coords[:, :, 1, :], pad_mask,
            )

        on_step = (prefix == "train")
        log_vals = {**losses, "ca_rmsd": ca_rmsd}
        for k, v in log_vals.items():
            self.log(f"{prefix}/{k}", v, prog_bar=True,
                     on_step=on_step, on_epoch=True, sync_dist=True)
        return losses["total"]

    def training_step(self, batch: dict, batch_idx: int) -> Tensor:
        return self._compute_loss(batch["coords"].float(),
                                  batch["seq"].long(), "train")

    def validation_step(self, batch: dict, batch_idx: int,
                        dataloader_idx: int = 0) -> None:
        self._compute_loss(batch["coords"].float(),
                           batch["seq"].long(), "val")

    def configure_optimizers(self):
        trainable = [p for p in self.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(trainable, lr=self.hparams.lr,
                                betas=(0.9, 0.95),
                                weight_decay=self.hparams.weight_decay)
        warmup = self.hparams.warmup_steps

        def lr_lambda(step):
            if step < warmup:
                return step / max(warmup, 1)
            return 1.0

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
        return {"optimizer": opt,
                "lr_scheduler": {"scheduler": sched, "interval": "step"}}


# ════════════════════════════════════════════════════════════════════════════
#                                                                            #
#  Part 3: ConformFlowLatentNF Lightning module                              #
#  (exact-likelihood training of the RealNVP flow over precomputed latents)  #
#                                                                            #
# ════════════════════════════════════════════════════════════════════════════

class ConformFlowLatentNF(pl.LightningModule):
    """Sequence-conditioned latent normalising flow.

    Trains a ``ProteinRealNVP`` by exact maximum likelihood on
    precomputed encoder latents (assumed already encoded with
    ``ConformFlowAutoencoder``'s encoder). No autoencoder is loaded
    here.

    Batch format
    ------------
    ``training_step`` expects ``{"latent": (B, L, M), "seq": (B, L)}``.
    Padded residues carry ``seq == 20`` and are zeroed in the latent.
    """

    def __init__(
        self,
        latent_dim:    int,
        d_model:       int   = 256,
        n_heads:       int   = 8,
        n_big_blocks:  int   = 12,
        n_layers:      int   = 4,
        lr:            float = 1e-4,
        weight_decay:  float = 1e-5,
        warmup_steps:  int   = 500,
        n_res:         int   = 512,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.flow = ProteinRealNVP(
            n_res=n_res, coord_dim=latent_dim,
            d_model=d_model, n_heads=n_heads,
            n_big_blocks=n_big_blocks, n_layers=n_layers,
        )
        self._latent_dim = latent_dim

    def _compute_loss(self, z: Tensor, seq: Tensor, prefix: str) -> Tensor:
        pad_mask = seq == PAD_TOKEN
        # zero out padded positions defensively.
        z = z * (~pad_mask).float().unsqueeze(-1)

        log_prob = self.flow.log_prob(z, seq, pad_mask)
        n_valid  = (~pad_mask).float().sum(-1).mean().clamp(min=1)
        nll      = -log_prob.mean() / n_valid

        # diagnostics
        valid = (~pad_mask).float().unsqueeze(-1)
        n_v   = valid.sum().clamp(min=1)
        z_mean   = (z * valid).sum() / (n_v * self._latent_dim)
        z_sq     = (z.pow(2) * valid).sum() / (n_v * self._latent_dim)
        z_std    = (z_sq - z_mean.pow(2)).clamp(min=0).sqrt()
        z_absmax = (z * valid).abs().max()

        on_step = (prefix == "train")
        for k, v in [("nll", nll), ("total", nll),
                     ("z_mean", z_mean), ("z_std", z_std), ("z_absmax", z_absmax)]:
            self.log(f"{prefix}/{k}", v, prog_bar=True,
                     on_step=on_step, on_epoch=True, sync_dist=True)
        return nll

    def training_step(self, batch: dict, batch_idx: int) -> Tensor:
        return self._compute_loss(batch["latent"].float(),
                                  batch["seq"].long(), "train")

    def validation_step(self, batch: dict, batch_idx: int,
                        dataloader_idx: int = 0) -> None:
        self._compute_loss(batch["latent"].float(),
                           batch["seq"].long(), "val")

    def on_load_checkpoint(self, checkpoint):
        """Strip frozen-encoder weights when resuming from a legacy
        encoder-in-the-loop checkpoint. The flow-only architecture is
        compatible; only the optimizer state for the flow is reused.
        """
        sd = checkpoint.get("state_dict", {})
        stripped = [k for k in list(sd.keys()) if k.startswith("encoder.")]
        for k in stripped:
            del sd[k]
        if stripped:
            print(f"[resume] stripped {len(stripped)} encoder.* keys from the "
                  f"checkpoint (this module has no encoder).")

    def configure_optimizers(self):
        opt = torch.optim.AdamW(self.parameters(), lr=self.hparams.lr,
                                betas=(0.9, 0.95),
                                weight_decay=self.hparams.weight_decay)
        warmup = self.hparams.warmup_steps

        def lr_lambda(step):
            if step < warmup:
                return step / max(warmup, 1)
            return 1.0

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
        return {"optimizer": opt,
                "lr_scheduler": {"scheduler": sched, "interval": "step"}}
