"""
Stage 2 Inference via Projected Langevin Energy Minimization:
  A_{t+1} = Proj_[0,1]( A_t - alpha_t * grad_A E(X, S, A_t) + sigma_t * N(0, I) )
  alpha_t = alpha0 * (1 - t / T)^beta
  T = 10, alpha0 = 0.1, beta = 0.5, noise = 0.01 (annealed), early stop when |dE| < eps.

Uses exact pixel-wise energy gradient (scaled by N = H*W because E is a spatial mean)
so alpha_t = 0.1 steps smoothly toward the verified energy minimum without blowing up.
"""

from dataclasses import dataclass
import time
from typing import List
import numpy as np
import torch

from data import resample_bands


@dataclass
class InferenceResult:
    final_map: np.ndarray            # (H, W) float32 in [0, 1]
    uncertainty_map: np.ndarray      # (H, W) float32 normalized inverse curvature
    step_maps: List[np.ndarray]      # list of (H, W) maps at t = 0..steps_taken
    energy_trace: List[float]        # scalar energy E_0 .. E_steps
    term_traces: dict                # {"spectral": [...], "spatial": [...], "prior": [...]}
    steps_taken: int
    early_stopped: bool
    runtime_sec: float


def run_ebt_inference(
    model,
    cube: np.ndarray,
    S_map: np.ndarray,
    A0_soft: np.ndarray,
    A0_binary: np.ndarray,
    device: torch.device,
    T: int = 10,
    alpha0: float = 0.1,
    beta: float = 0.5,
    noise_std: float = 0.01,
    early_stop_eps: float = 1e-4,
    use_lrsr: bool = True,
    use_spectral: bool = True,
    use_spatial: bool = True,
    use_prior: bool = True,
    target_bands: int = 128,
    seed: int = 42,
    extra_energy_fn=None,
) -> InferenceResult:
    t0 = time.perf_counter()
    model.eval()
    g = torch.Generator(device=device)
    g.manual_seed(seed)

    cube_res = resample_bands(cube, target_bands=target_bands)
    cube_t = torch.from_numpy(cube_res).permute(2, 0, 1).unsqueeze(0).to(device)
    S_t = torch.from_numpy(S_map).unsqueeze(0).unsqueeze(0).to(device)
    A0_bin_t = torch.from_numpy(A0_binary).float().unsqueeze(0).unsqueeze(0).to(device)
    H, W = S_map.shape
    N_pix = float(H * W)

    with torch.no_grad():
        cand = A0_bin_t if use_lrsr else None
        spec_emb, spatial_logits = model.encode_context(cube_t, S_t, candidate_mask=cand)

    if use_lrsr:
        A_t = torch.from_numpy(A0_soft).unsqueeze(0).unsqueeze(0).to(device).clamp(0.0, 1.0)
    else:
        A_t = torch.full_like(S_t, 0.25)

    step_maps = [A_t.squeeze().detach().cpu().numpy().astype(np.float32)]
    energy_trace: List[float] = []
    term_traces = {"spectral": [], "spatial": [], "prior": []}

    early_stopped = False
    steps_taken = 0

    def eval_E(A_var):
        e_scalar, terms = model.forward_energy(
            spec_emb, spatial_logits, A_var,
            use_spectral=use_spectral, use_spatial=use_spatial, use_prior=use_prior
        )
        if extra_energy_fn is not None:
            e_scalar = e_scalar + extra_energy_fn(A_var)
        return e_scalar, terms

    with torch.no_grad():
        e0, t0_dict = eval_E(A_t)
        energy_trace.append(float(e0.mean().item()))
        for k in term_traces:
            term_traces[k].append(float(t0_dict[k].mean().item()))

    for t in range(T):
        decay = (1.0 - t / float(max(1, T))) ** beta
        alpha_t = alpha0 * decay
        A_var = A_t.detach().clone().requires_grad_(True)
        e_val, _ = eval_E(A_var)
        # Sum over N_pix inside grad so gradient per pixel is independent of spatial resolution
        grad_A = torch.autograd.grad(e_val.sum() * N_pix, A_var, retain_graph=False)[0]
        grad_A = torch.clamp(grad_A, -3.0, 3.0)

        with torch.no_grad():
            sigma_t = noise_std * decay if noise_std > 0 else 0.0
            noise = torch.randn(A_t.shape, generator=g, device=device, dtype=A_t.dtype) * sigma_t if sigma_t > 0 else 0.0
            A_next = torch.clamp(A_t - alpha_t * grad_A + noise, 0.0, 1.0)
            e_next, t_next = eval_E(A_next)
            e_curr_val = float(e_next.mean().item())

        steps_taken = t + 1
        A_t = A_next
        step_maps.append(A_t.squeeze().detach().cpu().numpy().astype(np.float32))
        energy_trace.append(e_curr_val)
        for k in term_traces:
            term_traces[k].append(float(t_next[k].mean().item()))

        if t >= 2 and abs(energy_trace[-1] - energy_trace[-2]) < early_stop_eps:
            early_stopped = True
            break

    # Uncertainty estimation via diagonal Hessian finite difference at minimum
    h = 1e-2
    A_plus = torch.clamp(A_t + h, 0.0, 1.0).detach().requires_grad_(True)
    A_minus = torch.clamp(A_t - h, 0.0, 1.0).detach().requires_grad_(True)
    ep, _ = eval_E(A_plus)
    gp = torch.autograd.grad(ep.sum() * N_pix, A_plus)[0]
    em, _ = eval_E(A_minus)
    gm = torch.autograd.grad(em.sum() * N_pix, A_minus)[0]
    with torch.no_grad():
        hess_diag = torch.abs((gp - gm) / (2.0 * h)).squeeze()
        inv_curv = 1.0 / (hess_diag + 0.1)
        unc = inv_curv * (0.25 + 4.0 * A_t.squeeze() * (1.0 - A_t.squeeze()))
        u_min, u_max = float(unc.min()), float(unc.max())
        unc_norm = ((unc - u_min) / (u_max - u_min + 1e-8)).cpu().numpy().astype(np.float32)

    elapsed = time.perf_counter() - t0
    return InferenceResult(
        final_map=step_maps[-1],
        uncertainty_map=unc_norm,
        step_maps=step_maps,
        energy_trace=energy_trace,
        term_traces=term_traces,
        steps_taken=steps_taken,
        early_stopped=early_stopped,
        runtime_sec=elapsed,
    )
