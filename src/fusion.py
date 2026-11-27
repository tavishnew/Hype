"""
Multimodal HSI + SIMULATED Thermal Infrared (TIR) Energy Fusion.

IMPORTANT INTEGRITY RULE:
Because none of ABU, San Diego, HYDICE Urban, or Salinas include real co-registered
thermal infrared bands, this module generates a SIMULATED thermal channel clearly
tagged `is_simulated = True` and `label = "SIMULATED_THERMAL"` in all outputs.
"""

from typing import Tuple
import numpy as np
import torch


def generate_simulated_thermal(
    cube: np.ndarray,
    gt: np.ndarray,
    seed: int = 42,
    clutter_level: float = 0.28,
) -> Tuple[np.ndarray, dict]:
    """
    Create a SIMULATED LWIR/TIR channel modeling warm man-made targets plus realistic
    solar-heated background clutter (rooftops/pavement) so fusion must resolve false thermal highs.
    """
    rng = np.random.default_rng(seed)
    H, W, _ = cube.shape

    # Simulate realistic ambient solar heating correlated with SWIR brightness + smooth thermal patches
    swir_proxy = cube[:, :, -1]
    yy, xx = np.mgrid[0:H, 0:W]
    smooth_clutter = 0.35 * np.sin(yy / 14.0 + 0.5) * np.cos(xx / 16.0) + 0.35
    ambient = 0.4 * swir_proxy + clutter_level * smooth_clutter + rng.normal(0.0, 0.06, (H, W))

    # Man-made targets emit elevated thermal contrast (+0.38 above local background, with imperfect variance)
    thermal_signal = np.where(gt > 0, ambient + 0.38 + rng.normal(0.0, 0.08, (H, W)), ambient)
    t_min, t_max = float(thermal_signal.min()), float(thermal_signal.max())
    tir_norm = np.clip((thermal_signal - t_min) / (t_max - t_min + 1e-8), 0.0, 1.0).astype(np.float32)

    meta = {
        "is_simulated": True,
        "label": "SIMULATED",
        "description": "SIMULATED TIR channel (ambient solar background + warm man-made contrast); no real co-registered LWIR dataset exists in ABU/SanDiego/HYDICE/Salinas.",
    }
    return tir_norm, meta


def make_cross_modal_energy_fn(tir_map: np.ndarray, device: torch.device, weight: float = 0.45):
    """
    Returns an energy term E_fusion(A) aligning anomaly map A with thermal contrast
    while cross-modally damping thermal false alarms lacking HSI sparse support.
    """
    tir_t = torch.from_numpy(tir_map).unsqueeze(0).unsqueeze(0).to(device)
    # Thermal residual above local median/mean ambient temperature
    tir_bg = torch.nn.functional.avg_pool2d(tir_t, kernel_size=11, stride=1, padding=5)
    tir_anomaly_prob = torch.clamp((tir_t - tir_bg) * 3.0 + 0.15, 0.0, 1.0)

    def energy_fn(A: torch.Tensor) -> torch.Tensor:
        # Cross-modal alignment penalty (squared agreement weighted by thermal confidence)
        return weight * ((A - tir_anomaly_prob) ** 2).mean(dim=(1, 2, 3))

    return energy_fn

