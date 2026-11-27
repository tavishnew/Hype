"""
Baseline Anomaly Detectors evaluated on identical spatially blocked splits:
1. Global RX (Reed-Xiaoli Mahalanobis distance across full scene background)
2. Local RX (Dual-window outer-annulus vs inner-guard Mahalanobis distance)
3. LRSR-only (Stage 1 ADMM sparse residual map without Stage 2 EBT)
4. Spectral-Spatial Autoencoder (Generate-then-compare reconstruction error baseline)
"""

import time
from typing import Dict, List
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from data import resample_bands


def _normalize_map(m: np.ndarray) -> np.ndarray:
    m = m.astype(np.float32)
    lo, hi = float(np.min(m)), float(np.max(m))
    if hi > lo:
        return ((m - lo) / (hi - lo)).astype(np.float32)
    return np.zeros_like(m, dtype=np.float32)


def run_global_rx(cube: np.ndarray, reg: float = 1e-4) -> Dict:
    t0 = time.perf_counter()
    H, W, B = cube.shape
    X = cube.reshape(-1, B).astype(np.float64)
    mu = np.mean(X, axis=0, keepdims=True)
    Xc = X - mu
    cov = (Xc.T @ Xc) / max(1, X.shape[0] - 1) + reg * np.eye(B)
    inv_cov = np.linalg.pinv(cov)
    # Vectorized quadratic form x^T Sigma^{-1} x
    scores = np.sum((Xc @ inv_cov) * Xc, axis=1).reshape(H, W)
    elapsed = time.perf_counter() - t0
    return {"score_map": _normalize_map(scores), "runtime_sec": elapsed, "params": 0}


def run_local_rx(cube: np.ndarray, w_in: int = 3, w_out: int = 9, reg: float = 1e-2) -> Dict:
    """
    Fast vectorized/sliding dual-window Local RX using top-k spectral PCA projection
    (keeps runtime clean on 100x100 scenes while preserving local covariance estimation).
    """
    t0 = time.perf_counter()
    H, W, B = cube.shape
    X = cube.reshape(-1, B).astype(np.float32)
    mu_g = np.mean(X, axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(X - mu_g, full_matrices=False)
    # Project onto top-16 local subspace dims so local window covariance is well-conditioned
    k_dim = min(16, B)
    Xp = ((X - mu_g) @ Vt[:k_dim].T).reshape(H, W, k_dim)

    r_out = w_out // 2
    r_in = w_in // 2
    scores = np.zeros((H, W), dtype=np.float32)
    padded = np.pad(Xp, ((r_out, r_out), (r_out, r_out), (0, 0)), mode="reflect")

    # Mask for annulus
    yy, xx = np.mgrid[-r_out : r_out + 1, -r_out : r_out + 1]
    annulus = (np.maximum(np.abs(yy), np.abs(xx)) > r_in)

    eye_k = reg * np.eye(k_dim, dtype=np.float32)
    for y in range(H):
        for x in range(W):
            patch = padded[y : y + w_out, x : x + w_out]
            bg = patch[annulus]  # (M, k_dim)
            m = np.mean(bg, axis=0)
            bc = bg - m
            cov = (bc.T @ bc) / max(1, bg.shape[0] - 1) + eye_k
            diff = Xp[y, x] - m
            try:
                sol = np.linalg.solve(cov, diff)
                scores[y, x] = float(np.dot(diff, sol))
            except np.linalg.LinAlgError:
                scores[y, x] = float(np.dot(diff, diff))

    elapsed = time.perf_counter() - t0
    return {"score_map": _normalize_map(scores), "runtime_sec": elapsed, "params": 0}


class SpectralAutoencoder(nn.Module):
    """Generate-then-compare baseline: trained on train_mask to reconstruct normal spectra."""

    def __init__(self, in_bands: int = 128, latent_dim: int = 16):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_bands, 64),
            nn.GELU(),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 32),
            nn.GELU(),
            nn.Linear(32, 64),
            nn.GELU(),
            nn.Linear(64, in_bands),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


def train_and_eval_autoencoder(
    train_scenes: List[dict],
    device: torch.device,
    epochs: int = 20,
    lr: float = 1e-3,
    target_bands: int = 128,
) -> Dict:
    """
    Trains autoencoder strictly on normal/unlabeled pixels within train_mask
    (or unsupervised train_mask spectra, matching generate-then-compare setup),
    and returns trained model + helper to infer reconstruction error map.
    """
    ae = SpectralAutoencoder(in_bands=target_bands, latent_dim=16).to(device)
    opt = torch.optim.AdamW(ae.parameters(), lr=lr, weight_decay=1e-4)

    # Collect train_mask pixels only
    pix_batches = []
    for se in train_scenes:
        cr = resample_bands(se["cube"], target_bands=target_bands)
        m = se["train_mask"]
        pix_batches.append(torch.from_numpy(cr[m]).float())
    train_x = torch.cat(pix_batches, dim=0).to(device)

    ae.train()
    t0 = time.perf_counter()
    bs = 1024
    for _ in range(epochs):
        perm = torch.randperm(train_x.shape[0], device=device)
        for i in range(0, train_x.shape[0], bs):
            bx = train_x[perm[i : i + bs]]
            opt.zero_grad()
            recon = ae(bx)
            loss = F.mse_loss(recon, bx)
            loss.backward()
            opt.step()
    train_time = time.perf_counter() - t0
    params = sum(p.numel() for p in ae.parameters() if p.requires_grad)
    return {"model": ae, "train_time_sec": train_time, "params": params}


def infer_autoencoder(ae: nn.Module, cube: np.ndarray, device: torch.device, target_bands: int = 128) -> Dict:
    t0 = time.perf_counter()
    ae.eval()
    cr = resample_bands(cube, target_bands=target_bands)
    H, W, B = cr.shape
    x_t = torch.from_numpy(cr.reshape(-1, B)).float().to(device)
    with torch.no_grad():
        recon = ae(x_t)
        err = torch.mean((recon - x_t) ** 2, dim=1).reshape(H, W).cpu().numpy()
    elapsed = time.perf_counter() - t0
    return {"score_map": _normalize_map(err), "runtime_sec": elapsed}

