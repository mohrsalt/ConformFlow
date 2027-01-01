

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

class CrossAttention(nn.Module):
    """
    AlphaFold2 Algorithm 17: Template pointwise attention.
    Adapted from residue-pair level to residue level.

    B: batch size
    N: number of active residues
    K: number of templates
    H: number of attention heads
    C: dimension per head
    """

    def __init__(self, d_model: int = 256, n_heads: int = 4,
                 head_dim: int = 64):
        super().__init__()

        self.n_heads = n_heads
        self.head_dim = head_dim

        inner_dim = n_heads * head_dim

        self.q_proj = nn.Linear(d_model, inner_dim, bias=False)
        self.k_proj = nn.Linear(640, inner_dim, bias=False)
        self.v_proj = nn.Linear(640, inner_dim, bias=False)

        self.out_proj = nn.Linear(inner_dim, d_model)

    def forward(self, x: Tensor, templates: Tensor) -> Tensor:
        # x:         [B, N, 256]
        # templates: [B, N, K, 640]

        B, N, K, _ = templates.shape
        H = self.n_heads
        C = self.head_dim

        # Algorithm 17, line 1
        q = self.q_proj(x).reshape(B, N, H, C)

        # Algorithm 17, line 2
        k = self.k_proj(templates).reshape(B, N, K, H, C)
        v = self.v_proj(templates).reshape(B, N, K, H, C)

        # Algorithm 17, line 3
        scores = torch.einsum("bnhc,bnkhc->bnhk", q, k)
        scores = scores / (C ** 0.5)

        attn = torch.softmax(scores, dim=-1)  # [B, N, H, K]

        # Algorithm 17, line 4
        out = torch.einsum("bnhk,bnkhc->bnhc", attn, v)

        # Algorithm 17, line 5
        out = out.reshape(B, N, H * C)
        out = self.out_proj(out)

        # Algorithm 17, line 6
        return out  # [B, N, 256]


class CrossAttentionBlock(nn.Module):
    """
    Algorithm 17 with an external residual connection.
    The residual addition is outside Algorithm 17 itself.
    """

    def __init__(self, d_model: int = 256, n_heads: int = 4,
                 head_dim: int = 64):
        super().__init__()

        self.attn = CrossAttention(d_model, n_heads, head_dim)

    def forward(self, x: Tensor, templates: Tensor) -> Tensor:
        return x + self.attn(x, templates)
     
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
    

    def __init__(self, d_model: int = 256, n_heads: int = 8,
                 n_layers: int = 3,
                 bias: bool = False, qk_layernorm: bool = True):
        super().__init__()

        # # ESM-2 projection: 1280 → 512 → 256
        # self.seq_embed = nn.Sequential(
        #     nn.Linear(1280, 512,bias=False),
        #     nn.GELU(),
        #     nn.Linear(512, d_model,bias=False),
        # )

        # Atom37 coordinates → residue embedding: 111 → 256 → 256
        self.struc_embed = nn.Sequential(
            nn.Linear(37 * 3, d_model, bias=bias),
            nn.GELU(),
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model, bias=bias),
        )

        # Three joint self-attention blocks
        self.transformer = TransformerStack(
            d_model, n_heads, n_layers, bias, qk_layernorm
        )

        # One AF2-style template pointwise attention block
        self.cross_attention = CrossAttentionBlock(
            d_model=d_model,
            n_heads=4,
            head_dim=64,
        )

        # # MHT atom embedding projection: 512 → 256
        # self.mht_proj = nn.Linear(512, d_model, bias=False)

        # Three log-scales and three shifts per atom
        self.out_head = RegressionHead(d_model, output_dim=6)

        # Initialize coupling transformation at identity
        nn.init.zeros_(self.out_head[-1].weight)
        nn.init.zeros_(self.out_head[-1].bias)

    def forward(
        self,
        esm: Tensor,            # [B, L, 256]
        coords: Tensor,         # [B, L, 37, 3]
        templates: Tensor,      # [B, K, L, 640]
        mht: Tensor,            # [B, L, 37, 256]
        active_mask: Tensor,    # [B, L], True = updated residue
        pad_mask: Tensor,       # [B, L], True = padded residue
        dof_mask: Tensor,       # [B, L, 37, 3], True = valid DOF
    ) -> tuple[Tensor, Tensor]:

        # 1. Mask active residues, padding and invalid coordinates
        fixed_mask = ~active_mask & ~pad_mask

        frozen_coords = coords.masked_fill(
            ~(fixed_mask[..., None, None] & dof_mask), 0.0
        )

        # 2. Project sequence and structural embeddings
        x_seq = esm # [B, L, 256]
        x_struc = self.struc_embed(
            frozen_coords.flatten(-2)
        )                                                  # [B, L, 256]

        # 3. Three joint self-attention blocks
        x_struc = self.transformer(
            x_seq, x_struc, active_mask, pad_mask
        )                                                  # [B, L, 256]

        # 4. Select valid active residues across the batch
        active = active_mask & ~pad_mask

        # M = total active residues across all proteins
        x_active = x_struc[active]                         # [M, 256]

        # 5. Gather corresponding K ProtFormer embeddings
        templates = templates.transpose(1, 2)              # [B, L, K, 640]
        templates = templates[active]                      # [M, K, 640]

        # 6. Residue-wise template cross-attention
        # Each active residue attends only to its K templates
        x_active = self.cross_attention(
            x_active.unsqueeze(1),                         # [M, 1, 256]
            templates.unsqueeze(1),                        # [M, 1, K, 640]
        ).squeeze(1)                                       # [M, 256]

        # 7. Broadcast residue embeddings and add MHT embeddings
        x_atom = x_active.unsqueeze(1) + mht[active]       # [M, 37, 256]

        # 8. Shared atom-wise regression head
        params = self.out_head(x_atom)                     # [M, 37, 6]

        # 9. Restore original batch and residue dimensions
        all_params = params.new_zeros(*coords.shape[:-1], 6)
        all_params[active] = params                        # [B, L, 37, 6]

        log_scale, shift = all_params.chunk(2, dim=-1)

        # 10. Exclude invalid atoms and six rigid-body DOFs
        log_scale = log_scale.masked_fill(~dof_mask, 0.0)
        shift = shift.masked_fill(~dof_mask, 0.0)

        return log_scale, shift                            # [B, L, 37, 3] each


class CouplingLayer(nn.Module):
    """Masked affine coupling for atom37 Cartesian coordinates."""

    def __init__(self, mask_type: str, d_model: int = 256,
                 n_heads: int = 8, n_layers: int = 3):
        super().__init__()

        self.mask_type = mask_type

        self.net = CouplingTransformer(
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
        )

    def _mask(self, n: int, device: torch.device) -> Tensor:
        # Zero-based residue indexing
        idx = torch.arange(n, device=device)

        if self.mask_type == "alt_odd":
            return (idx % 2) == 1

        if self.mask_type == "alt_even":
            return (idx % 2) == 0

        raise ValueError(f"Unknown mask type: {self.mask_type}")

    def _params(
        self,
        x: Tensor,
        esm: Tensor,
        templates: Tensor,
        mht: Tensor,
        pad_mask: Tensor,
        dof_mask: Tensor,
    ) -> tuple[Tensor, Tensor]:

        B, L = x.shape[:2]

        active_mask = self._mask(L, x.device)
        active_mask = active_mask.unsqueeze(0).expand(B, -1)

        # Exclude padded residues
        active_mask = active_mask & ~pad_mask

        # Conditioner already zeros parameters for inactive
        # residues, invalid atoms and six rigid-body DOFs
        log_scale, shift = self.net(
            esm=esm,
            coords=x,
            templates=templates,
            mht=mht,
            active_mask=active_mask,
            pad_mask=pad_mask,
            dof_mask=dof_mask,
        )

        return log_scale, shift

    def forward(
        self,
        x: Tensor,              # [B, L, 37, 3]
        esm: Tensor,            # [B, L, 256]
        templates: Tensor,      # [B, K, L, 640]
        mht: Tensor,            # [B, L, 37, 256]
        pad_mask: Tensor,       # [B, L]
        dof_mask: Tensor,       # [B, L, 37, 3]
    ) -> tuple[Tensor, Tensor]:

        # Training: structure → noise
        log_scale, shift = self._params(
            x, esm, templates, mht, pad_mask, dof_mask
        )

        # Affine transformation
        y = x * log_scale.exp() + shift

        # Keep invalid coordinates at zero
        y = y.masked_fill(~dof_mask, 0.0)

        # Forward log-Jacobian per protein
        log_det = log_scale.float().sum(dim=(1, 2, 3))

        return y, log_det

    def inverse(
        self,
        y: Tensor,              # [B, L, 37, 3]
        esm: Tensor,            # [B, L, 256]
        templates: Tensor,      # [B, K, L, 640]
        mht: Tensor,            # [B, L, 37, 256]
        pad_mask: Tensor,       # [B, L]
        dof_mask: Tensor,       # [B, L, 37, 3]
    ) -> tuple[Tensor, Tensor]:

        # Inference: noise → structure
        log_scale, shift = self._params(
            y, esm, templates, mht, pad_mask, dof_mask
        )

        # Inverse affine transformation
        x = (y - shift) * (-log_scale).exp()

        # Keep invalid coordinates at zero
        x = x.masked_fill(~dof_mask, 0.0)

        # Inverse log-Jacobian per protein
        log_det = -log_scale.float().sum(dim=(1, 2, 3))

        return x, log_det

class BigBlock(nn.Module):
    """Two alternating affine coupling layers.
    Each valid residue is updated exactly once per BigBlock.
    """

    def __init__(self, d_model: int = 256, n_heads: int = 8,
                 n_layers: int = 3):
        super().__init__()

        self.layers = nn.ModuleList([
            CouplingLayer(
                mask_type=mt,
                d_model=d_model,
                n_heads=n_heads,
                n_layers=n_layers,
            )
            for mt in ["alt_odd", "alt_even"]
        ])

    def forward(
        self,
        x: Tensor,              # [B, L, 37, 3]
        esm: Tensor,            # [B, L, 256]
        templates: Tensor,      # [B, K, L, 640]
        mht: Tensor,            # [B, L, 37, 256]
        pad_mask: Tensor,       # [B, L]
        dof_mask: Tensor,       # [B, L, 37, 3]
    ) -> tuple[Tensor, Tensor]:

        # Training: structure → noise
        log_det = x.new_zeros(x.shape[0], dtype=torch.float32)

        for layer in self.layers:
            x, ld = layer(
                x, esm, templates, mht, pad_mask, dof_mask
            )
            log_det = log_det + ld

        return x, log_det

    def inverse(
        self,
        y: Tensor,              # [B, L, 37, 3]
        esm: Tensor,            # [B, L, 256]
        templates: Tensor,      # [B, K, L, 640]
        mht: Tensor,            # [B, L, 37, 256]
        pad_mask: Tensor,       # [B, L]
        dof_mask: Tensor,       # [B, L, 37, 3]
    ) -> tuple[Tensor, Tensor]:

        # Inference: noise → structure
        log_det = y.new_zeros(y.shape[0], dtype=torch.float32)

        for layer in reversed(self.layers):
            y, ld = layer.inverse(
                y, esm, templates, mht, pad_mask, dof_mask
            )
            log_det = log_det + ld

        return y, log_det


class ProteinRealNVP(nn.Module):
    """Conditional RealNVP over preprocessed local Cartesian coordinates.

    8 BigBlocks = 16 alternating affine coupling layers.

    Coordinate preprocessing and its Jacobian are handled separately.
    """

    def __init__(self, d_model: int = 256, n_heads: int = 8,
                 n_big_blocks: int = 8, n_layers: int = 3):
        super().__init__()
        # Shared ESM-2 projection
        self.seq_embed = nn.Sequential(
                        nn.Linear(1280, 512, bias=False),
                        nn.GELU(),
                        nn.Linear(512, d_model, bias=False),
                        )

        # Shared MHT projection
        self.mht_proj = nn.Linear(512, d_model, bias=False)
        self.blocks = nn.ModuleList([
            BigBlock(
                d_model=d_model,
                n_heads=n_heads,
                n_layers=n_layers,
            )
            for _ in range(n_big_blocks)
        ])

    def forward(
        self,
        x: Tensor,              # [B, L, 37, 3]
        esm: Tensor,            # [B, L, 1280]
        templates: Tensor,      # [B, K, L, 640]
        mht: Tensor,            # [B, L, 37, 512]
        pad_mask: Tensor,       # [B, L]
        dof_mask: Tensor,       # [B, L, 37, 3]
    ) -> tuple[Tensor, Tensor]:

        # Training: structure → Gaussian noise
        log_det = x.new_zeros(x.shape[0], dtype=torch.float32)
        esm = self.seq_embed(esm)    # [B, L, 256]
        mht = self.mht_proj(mht)    # [B, L, 37, 256]
        for block in self.blocks:
            x, ld = block(
                x, esm, templates, mht, pad_mask, dof_mask
            )
            log_det = log_det + ld

        return x, log_det

    @staticmethod
    def base_log_prob(z: Tensor, dof_mask: Tensor) -> Tensor:
        """Standard Gaussian log probability over 3N-6 valid DOFs."""

        # Number of valid coordinate dimensions per protein
        n_dims = dof_mask.sum(dim=(1, 2, 3)).float()

        # Exclude padded atoms, padded residues and six fixed DOFs
        z = z.float().masked_fill(~dof_mask, 0.0)

        log_pz = (
            -0.5 * z.square().sum(dim=(1, 2, 3))
            -0.5 * n_dims * math.log(2 * math.pi)
        )

        return log_pz  # [B]

    def log_prob(
        self,
        x: Tensor,
        esm: Tensor,
        templates: Tensor,
        mht: Tensor,
        pad_mask: Tensor,
        dof_mask: Tensor,
    ) -> Tensor:

        z, log_det = self.forward(
            x, esm, templates, mht, pad_mask, dof_mask
        )

        log_pz = self.base_log_prob(z, dof_mask)

        # Density in preprocessed coordinate space
        return log_pz + log_det  # [B]

    def inverse(
        self,
        z: Tensor,
        esm: Tensor,
        templates: Tensor,
        mht: Tensor,
        pad_mask: Tensor,
        dof_mask: Tensor,
    ) -> tuple[Tensor, Tensor]:

        # Inference: Gaussian noise → structure
        log_det = z.new_zeros(z.shape[0], dtype=torch.float32)
        esm = self.seq_embed(esm)    # [B, L, 256]
        mht = self.mht_proj(mht)    # [B, L, 37, 256]
        for block in reversed(self.blocks):
            z, ld = block.inverse(
                z, esm, templates, mht, pad_mask, dof_mask
            )
            log_det = log_det + ld

        return z, log_det

    @torch.no_grad()
    def sample(
        self,
        esm: Tensor,
        templates: Tensor,
        mht: Tensor,
        pad_mask: Tensor,
        dof_mask: Tensor,
    ) -> tuple[Tensor, Tensor]:

        # Sample standard Gaussian noise
        z = torch.randn(
            dof_mask.shape,
            device=esm.device,
            dtype=torch.float32,
        )

        # Retain only 3N-6 valid DOFs
        z = z.masked_fill(~dof_mask, 0.0)

        # Base log probability
        log_pz = self.base_log_prob(z, dof_mask)

        # Generate conformations
        x, inverse_log_det = self.inverse(
            z, esm, templates, mht, pad_mask, dof_mask
        )

        # Compute log q(x) in the same inverse pass
        log_q = log_pz - inverse_log_det

        # Coordinate preprocessing Jacobian still needs to be applied
        return x, log_q




# ════════════════════════════════════════════════════════════════════════════
#                                                                            #
#  Part 3: ConformFlowLatentNF Lightning module                              #
#  (exact-likelihood training of the RealNVP flow over precomputed latents)  #
#                                                                            #
# ════════════════════════════════════════════════════════════════════════════
from coordinates import get_dof_mask, SCALE


class ConformFlowLatentNF(pl.LightningModule):
    """Conditional normalizing flow over local Cartesian coordinates."""

    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 8,
        n_big_blocks: int = 8,
        n_layers: int = 3,
        lr: float = 1e-4,
        weight_decay: float = 1e-5,
        warmup_steps: int = 500,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.flow = ProteinRealNVP(
            d_model=d_model,
            n_heads=n_heads,
            n_big_blocks=n_big_blocks,
            n_layers=n_layers,
        )

    @staticmethod
    def preprocess(coords: Tensor, dof_mask: Tensor) -> Tensor:
        """Convert Cartesian coordinates in Å to flow inputs."""

        # 1. Centre on the first residue's Cα
        origin = coords[:, 0, 1, :]                         # [B, 3]
        coords = coords - origin[:, None, None, :]

        # 2. Construct a protein-wide frame using Gram–Schmidt
        N = coords[:, 0, 0, :]
        C = coords[:, 0, 2, :]
        cross = torch.linalg.cross(N, C, dim=-1)

        if (torch.linalg.norm(cross, dim=-1) < 1e-6).any():
          raise ValueError("Degenerate first-residue backbone frame")
          
        e1 = F.normalize(N, dim=-1)

        projection = (C * e1).sum(dim=-1, keepdim=True)
        e2 = F.normalize(C - projection * e1, dim=-1)

        e3 = torch.linalg.cross(e1, e2, dim=-1)

        frame = torch.stack([e1, e2, e3], dim=-1)          # [B, 3, 3]

        # 3. Rotate all atoms into the local frame
        x = torch.einsum("blij,bjk->blik", coords, frame)

        # 4. Scale coordinates by 16 Å
        x = x / SCALE

        # 5. Log-transform the two strictly positive coordinates
        x[:, 0, 0, 0] = torch.log(x[:, 0, 0, 0])          # N_x
        x[:, 0, 2, 1] = torch.log(x[:, 0, 2, 1])          # C_y

        # 6. Zero invalid atoms and six rigid-body DOFs
        return x.masked_fill(~dof_mask, 0.0)

    @staticmethod
    def postprocess(x: Tensor, dof_mask: Tensor) -> Tensor:
        """Restore local Cartesian coordinates in Å."""

        coords = x.clone()

        # Undo log transformations
        coords[:, 0, 0, 0] = torch.exp(x[:, 0, 0, 0])
        coords[:, 0, 2, 1] = torch.exp(x[:, 0, 2, 1])

        # Undo scaling
        coords = coords * SCALE

        return coords.masked_fill(~dof_mask, 0.0)

    @staticmethod
    def coordinate_log_det(x: Tensor, dof_mask: Tensor) -> Tensor:
        """Forward preprocessing correction for physical log density.

        x contains scaled, log-transformed local coordinates.
        Global translation and rotation are integrated out.
        """

        n_dims = dof_mask.sum(dim=(1, 2, 3)).float()        # 3N - 6

        # Recover log distances in Å
        log_x_N = x[:, 0, 0, 0].float() + math.log(SCALE)
        log_y_C = x[:, 0, 2, 1].float() + math.log(SCALE)

        # Scaling of the remaining D-2 coordinates
        log_det_scale = -(n_dims - 2) * math.log(SCALE)

        # Log transformation of N_x and C_y
        log_det_log = -log_x_N - log_y_C

        # Rigid-motion volume factor: x_N² * y_C
        log_det_frame = -2 * log_x_N - log_y_C

        return log_det_scale + log_det_log + log_det_frame

    def _compute_loss(self, batch: dict, prefix: str) -> Tensor:

        coords = batch["coords"].float()
        esm = batch["esm2"].float()
        templates = batch["templates"].float()
        mht = batch["mht"].float()

        pad_mask = ~batch["residue_mask"].bool()
        atom_mask = batch["atom_mask"].bool()
        atom_mask = atom_mask & ~pad_mask.unsqueeze(-1)
        if not atom_mask[:, 0, :3].all():
          raise ValueError("First residue requires N, CA and C")
        dof_mask = get_dof_mask(atom_mask)

        # Coordinate preprocessing in full precision
        with torch.autocast(device_type=coords.device.type, enabled=False):
            x = self.preprocess(coords, dof_mask)
            coord_ld = self.coordinate_log_det(x, dof_mask)

        # Structure → Gaussian noise
        z, flow_ld = self.flow(
            x, esm, templates, mht, pad_mask, dof_mask
        )

        # Exact log density including coordinate corrections
        log_pz = self.flow.base_log_prob(z, dof_mask)
        log_q = log_pz + flow_ld + coord_ld

        # Negative log-likelihood per valid coordinate dimension
        n_dims = dof_mask.sum(dim=(1, 2, 3)).float()
        nll = -(log_q / n_dims).mean()

        # Gaussian diagnostics
        with torch.no_grad():
            valid_z = z[dof_mask].float()

            metrics = {
                "nll": nll,
                "total": nll,
                "z_mean": valid_z.mean(),
                "z_std": valid_z.std(unbiased=False),
                "z_absmax": valid_z.abs().max(),
            }

        for name, value in metrics.items():
            self.log(
                f"{prefix}/{name}",
                value,
                prog_bar=True,
                on_step=(prefix == "train"),
                on_epoch=True,
                sync_dist=True,
                batch_size=coords.shape[0],
            )

        return nll

    def training_step(self, batch: dict, batch_idx: int) -> Tensor:
        return self._compute_loss(batch, "train")

    def validation_step(
        self,
        batch: dict,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        self._compute_loss(batch, "val")

    @torch.no_grad()
    def sample(self, batch: dict) -> tuple[Tensor, Tensor]:
        """Generate conformations and their corrected log densities."""

        esm = batch["esm2"].float()
        templates = batch["templates"].float()
        mht = batch["mht"].float()

        pad_mask = ~batch["residue_mask"].bool()
        atom_mask = batch["atom_mask"].bool()
        atom_mask = atom_mask & ~pad_mask.unsqueeze(-1)

        dof_mask = get_dof_mask(atom_mask)

        # Gaussian noise → preprocessed coordinates
        x, log_q = self.flow.sample(
            esm, templates, mht, pad_mask, dof_mask
        )

        with torch.autocast(device_type=x.device.type, enabled=False):

            # Apply the same density correction as during training
            log_q = log_q + self.coordinate_log_det(x.float(), dof_mask)
            
            # Restore local Cartesian coordinates in Å
            coords = self.postprocess(x.float(), dof_mask)
            if ((coords[:, 0, 0, 0] * coords[:, 0, 2, 1]) < 1e-6).any():
              raise ValueError("Degenerate generated backbone frame")
        return coords, log_q  # [B, L, 37, 3], [B]

    def configure_optimizers(self):

        opt = torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams.lr,
            betas=(0.9, 0.95),
            weight_decay=self.hparams.weight_decay,
        )

        warmup = self.hparams.warmup_steps

        def lr_lambda(step):
            if step < warmup:
                return step / max(warmup, 1)
            return 1.0

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

        return {
            "optimizer": opt,
            "lr_scheduler": {
                "scheduler": sched,
                "interval": "step",
            },
        }
