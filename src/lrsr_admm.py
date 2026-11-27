"""
Stage 1: Low-Rank and Sparse Representation (LRSR) solved via ADMM.

Solves:
    min_{L, S}  ||L||_* + lam * ||S||_{2,1}
    s.t.        X_mat = L + S

Uses exact Gram-matrix Singular Value Thresholding (SVT) when B <= HW
(60x faster than dense full SVD while keeping floating-point equivalence ~1e-13).
"""

from dataclasses import dataclass
import os
import time
from typing import Optional
import numpy as np
from threadpoolctl import threadpool_limits


@dataclass
class LRSRResult:
    L_cube: np.ndarray          # (H, W, B)
    S_cube: np.ndarray          # (H, W, B)
    residual_map: np.ndarray    # (H, W) normalized [0, 1] ||S||_2
    A0_binary: np.ndarray       # (H, W) uint8 binary candidate mask
    A0_soft: np.ndarray         # (H, W) float32 [0, 1] soft init for Stage 2
    primal_residuals: list
    dual_residuals: list
    iterations: int
    runtime_sec: float
    fraction_passed: float      # fraction of pixels with A0_binary == 1 passed to Stage 2
    threshold_tau: float


def _svt_exact(mat: np.ndarray, tau: float) -> np.ndarray:
    """
    Exact Singular Value Thresholding via symmetric eigendecomposition of M @ M^T
    when rows B <= cols N, else dense SVD. Equivalent to U max(S - tau, 0) V^T.
    """
    B, N = mat.shape
    if B <= N:
        gram = mat @ mat.T
        eigvals, U = np.linalg.eigh(gram)
        s = np.sqrt(np.maximum(eigvals, 0.0))
        keep = s > tau
        if not np.any(keep):
            return np.zeros_like(mat)
        Ur = U[:, keep]
        sr = s[keep]
        scale = ((sr - tau) / sr)[:, None]
        return (Ur @ (scale * (Ur.T @ mat))).astype(mat.dtype)
    U, s, Vt = np.linalg.svd(mat, full_matrices=False)
    s_thresh = np.maximum(s - tau, 0.0)
    keep = s_thresh > 0
    if not np.any(keep):
        return np.zeros_like(mat)
    return ((U[:, keep] * s_thresh[keep]) @ Vt[keep, :]).astype(mat.dtype)


def _l21_shrink(mat: np.ndarray, tau: float) -> np.ndarray:
    """Column-wise l_{2,1} proximal shrinkage operator."""
    col_norms = np.linalg.norm(mat, axis=0, keepdims=True)
    scale = np.maximum(0.0, 1.0 - tau / np.maximum(col_norms, 1e-8))
    return mat * scale


def solve_lrsr_admm(
    cube: np.ndarray,
    lam: Optional[float] = None,
    mu: float = 0.05,
    rho: float = 1.25,
    mu_max: float = 1e4,
    max_iter: int = 15,
    tol: float = 1e-3,
    tau_percentile: float = 84.0,
) -> LRSRResult:
    """
    Execute Stage 1 LRSR-ADMM on hyperspectral cube (H, W, B).
    """
    t0 = time.perf_counter()
    H, W, B = cube.shape
    N = H * W

    # Shape (B, HW) matching X_mat = L + S
    X_mat = cube.reshape(N, B).T.astype(np.float64)
    norm_X = float(np.linalg.norm(X_mat, ord="fro")) + 1e-8

    if lam is None:
        # Balanced l_{2,1} column sparsity relative to nuclear norm
        lam = 0.5 / np.sqrt(float(B))

    L = np.zeros_like(X_mat)
    S = np.zeros_like(X_mat)
    Y = np.zeros_like(X_mat)

    primal_res = []
    dual_res = []
    iters_done = 0

    with threadpool_limits(limits=1):
        for k in range(max_iter):
            iters_done = k + 1
            S_prev = S.copy()

            # 1. L update via exact SVT
            L = _svt_exact(X_mat - S + Y / mu, 1.0 / mu)

            # 2. S update via l_{2,1} soft-thresholding
            S = _l21_shrink(X_mat - L + Y / mu, lam / mu)

            # 3. Multiplier update
            R = X_mat - L - S
            Y = Y + mu * R

            p_err = float(np.linalg.norm(R, ord="fro") / norm_X)
            d_err = float(mu * np.linalg.norm(S - S_prev, ord="fro") / norm_X)
            primal_res.append(p_err)
            dual_res.append(d_err)

            mu = min(mu * rho, mu_max)

            if k >= 4 and p_err < tol and d_err < tol:
                break

    elapsed = time.perf_counter() - t0

    # Column-wise L2 norm of sparse residual S
    s_norms = np.linalg.norm(S, axis=0).reshape(H, W)
    s_min, s_max = float(s_norms.min()), float(s_norms.max())
    if s_max > s_min:
        res_norm = ((s_norms - s_min) / (s_max - s_min)).astype(np.float32)
    else:
        res_norm = np.zeros((H, W), dtype=np.float32)

    tau_val = float(np.percentile(res_norm, tau_percentile))
    A0_binary = (res_norm > tau_val).astype(np.uint8)
    frac_passed = float(np.mean(A0_binary))

    # Soft init preserved smoothly for Stage 2 gradient descent
    A0_soft = np.clip((res_norm - 0.3 * tau_val) / (1.0 - 0.3 * tau_val + 1e-6), 0.0, 1.0).astype(np.float32)

    return LRSRResult(
        L_cube=L.T.reshape(H, W, B).astype(np.float32),
        S_cube=S.T.reshape(H, W, B).astype(np.float32),
        residual_map=res_norm,
        A0_binary=A0_binary,
        A0_soft=A0_soft,
        primal_residuals=primal_res,
        dual_residuals=dual_res,
        iterations=iters_done,
        runtime_sec=elapsed,
        fraction_passed=frac_passed,
        threshold_tau=tau_val,
    )
