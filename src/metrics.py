"""
Evaluation metrics strictly evaluated on disjoint spatial masks (val or test).
Never tunes thresholds on test_mask: optimal F1 threshold is calibrated on val_mask
and applied frozen to test_mask.
"""

from typing import Dict, Tuple
import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE)."""
    y_prob = np.clip(y_prob, 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            in_bin = (y_prob >= lo) & (y_prob <= hi)
        else:
            in_bin = (y_prob >= lo) & (y_prob < hi)
        count = int(np.sum(in_bin))
        if count > 0:
            acc = float(np.mean(y_true[in_bin]))
            conf = float(np.mean(y_prob[in_bin]))
            ece += (count / float(n)) * abs(acc - conf)
    return float(ece)


def find_optimal_threshold(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Find threshold maximizing F1 strictly on validation pixels."""
    if len(np.unique(y_true)) < 2:
        return 0.5
    best_th, best_f1 = 0.5, -1.0
    for th in np.linspace(0.1, 0.95, 35):
        preds = (y_score >= th).astype(np.uint8)
        f1 = f1_score(y_true, preds, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_th = float(th)
    return best_th


def evaluate_predictions(
    score_map: np.ndarray,
    gt: np.ndarray,
    eval_mask: np.ndarray,
    val_mask: np.ndarray = None,
    fixed_threshold: float = None,
) -> Dict[str, float]:
    """
    Compute PR-AUC (primary), F1, ROC-AUC, ECE on eval_mask pixels.
    If fixed_threshold is None and val_mask is given, picks F1 threshold on val_mask only.
    """
    y_true = gt[eval_mask].astype(np.uint8)
    y_score = np.clip(score_map[eval_mask].astype(np.float64), 0.0, 1.0)

    # Degenerate check if eval_mask lacks positives
    if len(np.unique(y_true)) < 2:
        return {
            "pr_auc": float("nan"),
            "roc_auc": float("nan"),
            "f1": float("nan"),
            "ece": float(compute_ece(y_true, y_score)),
            "threshold_used": float(fixed_threshold if fixed_threshold is not None else 0.5),
            "pos_pixels": int(np.sum(y_true)),
            "total_pixels": int(len(y_true)),
        }

    if fixed_threshold is not None:
        th = float(fixed_threshold)
    elif val_mask is not None and len(np.unique(gt[val_mask])) >= 2:
        th = find_optimal_threshold(gt[val_mask].astype(np.uint8), np.clip(score_map[val_mask], 0.0, 1.0))
    else:
        th = float(np.percentile(y_score, 95))

    pr_auc = float(average_precision_score(y_true, y_score))
    roc_auc = float(roc_auc_score(y_true, y_score))
    f1 = float(f1_score(y_true, (y_score >= th).astype(np.uint8), zero_division=0))
    ece = float(compute_ece(y_true, y_score))

    return {
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "f1": f1,
        "ece": ece,
        "threshold_used": th,
        "pos_pixels": int(np.sum(y_true)),
        "total_pixels": int(len(y_true)),
    }


def count_model_params_and_flops(model, H: int = 100, W: int = 100, candidate_frac: float = 0.15) -> Tuple[int, float]:
    """
    Exact trainable parameter count + analytical FLOPs estimate for (H, W) scene
    taking Stage 1 candidate fraction into account for SpectralTransformerEncoder.
    """
    import torch
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # Spectral Transformer FLOPs per active pixel (2 layers, P=16 tokens, d=64, ff=128)
    d = model.spectral_enc.embed_dim
    P = model.spectral_enc.num_tokens
    tw = model.spectral_enc.token_width
    L = len(model.spectral_enc.transformer.layers)
    active_pixels = H * W * candidate_frac
    # proj: 2*P*tw*d; per layer attn: 4*P*d^2 + 2*P^2*d; ffn: 2*2*P*d*(2d)
    flops_per_pix = 2 * P * tw * d + L * (4 * P * d * d + 2 * P * P * d + 8 * P * d * d)
    spec_flops = active_pixels * flops_per_pix

    # SpatialContextEncoder convs + 8x8 attn: ~2 * 3*3*32*(3 + 32 + 64) * H*W
    spat_flops = 2 * H * W * (3 * 3 * 32 * (3 + 32 + 64) + 32)
    total_gflops = float((spec_flops + spat_flops) / 1e9)
    return int(params), round(total_gflops, 4)

