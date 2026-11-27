"""
Stage 2: Energy-Based Transformer (EBT) for Verification-Driven Anomaly Detection.
Uses an 8-token Spectral Transformer Encoder (embed_dim=48, 2 layers) on Stage 1
candidate regions ("cheap first, careful second") + SpatialContextEncoder over S.
"""

from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from energy import EnergyTerms


class SpectralTransformerEncoder(nn.Module):
    """Lightweight Transformer over contiguous spectral band tokens."""

    def __init__(
        self,
        in_bands: int = 128,
        num_tokens: int = 8,
        embed_dim: int = 48,
        nhead: int = 4,
        num_layers: int = 2,
    ):
        super().__init__()
        assert in_bands % num_tokens == 0
        self.in_bands = in_bands
        self.num_tokens = num_tokens
        self.token_width = in_bands // num_tokens
        self.embed_dim = embed_dim

        self.token_proj = nn.Linear(self.token_width, embed_dim)
        self.pos_emb = nn.Parameter(torch.randn(1, num_tokens, embed_dim) * 0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=nhead,
            dim_feedforward=embed_dim * 2,
            dropout=0.05,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(embed_dim)

    def _encode_pixels(self, pix_seq: torch.Tensor, chunk_size: int = 4096) -> torch.Tensor:
        M = pix_seq.shape[0]
        if M == 0:
            return torch.zeros(0, self.embed_dim, device=pix_seq.device, dtype=pix_seq.dtype)
        outs = []
        for start in range(0, M, chunk_size):
            sub = pix_seq[start : start + chunk_size]
            seq = sub.reshape(-1, self.num_tokens, self.token_width)
            tokens = self.token_proj(seq) + self.pos_emb
            enc = self.norm(self.transformer(tokens))
            outs.append(enc.mean(dim=1))
        return torch.cat(outs, dim=0)

    def forward(
        self,
        cube: torch.Tensor,
        candidate_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, C, H, W = cube.shape
        flat_pix = cube.permute(0, 2, 3, 1).reshape(B * H * W, C)

        if candidate_mask is None:
            enc = self._encode_pixels(flat_pix)
            return enc.reshape(B, H, W, self.embed_dim).permute(0, 3, 1, 2)

        dilated = F.max_pool2d(candidate_mask.float(), kernel_size=3, stride=1, padding=1) > 0.5
        active_idx = dilated.reshape(-1)

        out_flat = torch.zeros(B * H * W, self.embed_dim, device=cube.device, dtype=cube.dtype)
        if active_idx.any():
            out_flat[active_idx] = self._encode_pixels(flat_pix[active_idx])

        if (~active_idx).any():
            bg_proto_in = flat_pix[~active_idx].mean(dim=0, keepdim=True)
            bg_emb = self._encode_pixels(bg_proto_in)
            out_flat[~active_idx] = bg_emb.expand((~active_idx).sum(), -1)

        return out_flat.reshape(B, H, W, self.embed_dim).permute(0, 3, 1, 2)


class SpatialContextEncoder(nn.Module):
    """Encodes Stage 1 sparse residual and local contrast using crisp 1x1 + conv + 2D attention."""

    def __init__(self, hidden: int = 32):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, hidden, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.attn = nn.MultiheadAttention(embed_dim=hidden, num_heads=4, batch_first=True)
        self.head = nn.Sequential(
            nn.Conv2d(hidden * 2, hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden, 1, kernel_size=1),
        )
        # Learnable skip projection from crisp Stage 1 residual so small 1-3px targets stay sharp
        self.s_skip_scale = nn.Parameter(torch.tensor(4.0))
        self.s_skip_bias = nn.Parameter(torch.tensor(-2.0))

    def forward(self, S_map: torch.Tensor) -> torch.Tensor:
        B, _, H, W = S_map.shape
        local_mean = F.avg_pool2d(S_map, kernel_size=5, stride=1, padding=2)
        local_var = F.avg_pool2d((S_map - local_mean) ** 2, kernel_size=5, stride=1, padding=2)
        local_std = torch.sqrt(local_var + 1e-6)
        feats_in = torch.cat([S_map, S_map - local_mean, local_std], dim=1)

        local_feat = self.stem(feats_in)
        coarse = F.adaptive_avg_pool2d(local_feat, (8, 8))
        seq = coarse.flatten(2).transpose(1, 2)
        attn_out, _ = self.attn(seq, seq, seq)
        attn_grid = attn_out.transpose(1, 2).reshape(B, local_feat.shape[1], 8, 8)
        up_global = F.interpolate(attn_grid, size=(H, W), mode="bilinear", align_corners=False)

        ctx_logits = self.head(torch.cat([local_feat, up_global], dim=1))
        return ctx_logits + self.s_skip_scale * S_map + self.s_skip_bias


class HyperspectralEBT(nn.Module):
    def __init__(
        self,
        in_bands: int = 128,
        embed_dim: int = 48,
        num_prototypes: int = 6,
        expected_area_frac: float = 0.02,
    ):
        super().__init__()
        self.spectral_enc = SpectralTransformerEncoder(
            in_bands=in_bands, num_tokens=8, embed_dim=embed_dim, nhead=4, num_layers=2
        )
        self.spatial_enc = SpatialContextEncoder(hidden=32)
        self.energy_fn = EnergyTerms(
            num_prototypes=num_prototypes,
            embed_dim=embed_dim,
            expected_area_frac=expected_area_frac,
        )

    def encode_context(
        self,
        cube: torch.Tensor,
        S_map: torch.Tensor,
        candidate_mask: Optional[torch.Tensor] = None,
    ):
        spec_emb = self.spectral_enc(cube, candidate_mask=candidate_mask)
        spatial_logits = self.spatial_enc(S_map)
        return spec_emb, spatial_logits

    def forward_energy(
        self,
        spec_emb: torch.Tensor,
        spatial_logits: torch.Tensor,
        A: torch.Tensor,
        use_spectral: bool = True,
        use_spatial: bool = True,
        use_prior: bool = True,
        return_pixel_map: bool = False,
        region_mask: torch.Tensor = None,
    ):
        return self.energy_fn.compute_terms(
            spec_emb,
            spatial_logits,
            A,
            use_spectral=use_spectral,
            use_spatial=use_spatial,
            use_prior=use_prior,
            return_pixel_map=return_pixel_map,
            region_mask=region_mask,
        )
