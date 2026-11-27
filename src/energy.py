"""
Energy terms for Verification-Driven Hyperspectral Anomaly Detection:
  E(X, S, A) = E_spectral + E_spatial + E_prior

Uses bounded-gradient quadratic/Charbonnier TV (w_tv ~ 0.02) so small 2-3 pixel anomalies
are preserved cleanly while Langevin noise (sigma=0.01) never spikes TV gradient.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class EnergyTerms(nn.Module):
    def __init__(
        self,
        num_prototypes: int = 6,
        embed_dim: int = 48,
        expected_area_frac: float = 0.02,
    ):
        super().__init__()
        self.num_prototypes = num_prototypes
        self.embed_dim = embed_dim

        self.prototypes = nn.Parameter(torch.randn(num_prototypes, embed_dim) * 0.1)
        self.raw_spec_thresh = nn.Parameter(torch.tensor(0.20))
        self.raw_w_spec = nn.Parameter(torch.tensor(1.0))
        self.raw_w_spat = nn.Parameter(torch.tensor(1.5))
        self.raw_w_tv = nn.Parameter(torch.tensor(-3.0))    # softplus(-3.0) ~ 0.048
        self.raw_w_area = nn.Parameter(torch.tensor(-0.5))  # softplus(-0.5) ~ 0.47
        self.expected_area_frac = expected_area_frac

    def compute_terms(
        self,
        spec_emb: torch.Tensor,        # (B, D, H, W)
        spatial_logits: torch.Tensor,  # (B, 1, H, W)
        A: torch.Tensor,               # (B, 1, H, W) in [0, 1]
        use_spectral: bool = True,
        use_spatial: bool = True,
        use_prior: bool = True,
        return_pixel_map: bool = False,
        region_mask: torch.Tensor = None,  # Optional (B, 1, H, W) bool for masked train/val E
    ):
        B, _, H, W = A.shape

        def _masked_mean(t: torch.Tensor) -> torch.Tensor:
            if region_mask is not None and region_mask.any():
                m = region_mask.float()
                return (t * m).sum(dim=(1, 2, 3)) / m.sum(dim=(1, 2, 3)).clamp(min=1.0)
            return t.mean(dim=(1, 2, 3))

        # 1. E_spectral: quadratic alignment toward prototype match target
        if use_spectral:
            z = F.normalize(spec_emb, dim=1)
            p = F.normalize(self.prototypes, dim=1)
            sim = torch.einsum("bdhw,kd->bkhw", z, p)
            max_sim, _ = torch.max(sim, dim=1, keepdim=True)

            tau_s = torch.tanh(self.raw_spec_thresh) * 0.4 + 0.35
            spec_target = torch.sigmoid((max_sim - tau_s) * 5.0)
            e_spec_pix = 0.5 * (A - spec_target) ** 2
            w_spec = F.softplus(self.raw_w_spec)
            e_spectral = w_spec * _masked_mean(e_spec_pix)
        else:
            e_spec_pix = torch.zeros_like(A)
            e_spectral = torch.zeros(B, device=A.device, dtype=A.dtype)

        # 2. E_spatial: consistency with Stage 1 sparse component via learned spatial encoder
        if use_spatial:
            target_prob = torch.sigmoid(spatial_logits)
            e_spat_pix = 0.5 * (A - target_prob) ** 2
            w_spat = F.softplus(self.raw_w_spat)
            e_spatial = w_spat * _masked_mean(e_spat_pix)
        else:
            e_spat_pix = torch.zeros_like(A)
            e_spatial = torch.zeros(B, device=A.device, dtype=A.dtype)

        # 3. E_prior: Smooth quadratic gradient TV + expected anomaly area deviation
        if use_prior:
            dx = A[:, :, :, 1:] - A[:, :, :, :-1]
            dy = A[:, :, 1:, :] - A[:, :, :-1, :]
            # Charbonnier with eps=0.04 keeps gradient bounded and quadratic near 0
            tv = 0.5 * (
                (torch.sqrt(dx * dx + 0.04) - 0.2).mean(dim=(1, 2, 3))
                + (torch.sqrt(dy * dy + 0.04) - 0.2).mean(dim=(1, 2, 3))
            )
            area_dev = (_masked_mean(A) - self.expected_area_frac) ** 2
            w_tv = F.softplus(self.raw_w_tv)
            w_area = F.softplus(self.raw_w_area)
            e_prior = w_tv * tv + w_area * area_dev
        else:
            e_prior = torch.zeros(B, device=A.device, dtype=A.dtype)

        total_energy = e_spectral + e_spatial + e_prior

        if return_pixel_map:
            return total_energy, {
                "spectral": e_spectral,
                "spatial": e_spatial,
                "prior": e_prior,
                "pixel_energy": (
                    F.softplus(self.raw_w_spec) * e_spec_pix if use_spectral else 0.0
                ) + (
                    F.softplus(self.raw_w_spat) * e_spat_pix if use_spatial else 0.0
                ),
            }
        return total_energy, {
            "spectral": e_spectral,
            "spatial": e_spatial,
            "prior": e_prior,
        }
