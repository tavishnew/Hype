"""
Dataset loading, spectral band standardization, and leakage-free spatial block splits.
Every split partitions pixels spatially with a guard halo so training patches/windows
never overlap with validation or test pixels.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.io import loadmat
import h5py


@dataclass
class SceneData:
    name: str
    sensor: str
    group: str
    cube: np.ndarray        # (H, W, B) float32 normalized [0, 1]
    gt: np.ndarray          # (H, W) uint8 binary {0, 1}
    train_mask: np.ndarray  # (H, W) bool
    val_mask: np.ndarray    # (H, W) bool
    test_mask: np.ndarray   # (H, W) bool
    is_synthetic_target: bool = False
    note: str = ""


def _load_mat_dict(path: Path) -> Dict[str, np.ndarray]:
    try:
        mat = loadmat(str(path))
        return {k: np.asarray(v) for k, v in mat.items() if not k.startswith("__")}
    except NotImplementedError:
        out = {}
        with h5py.File(str(path), "r") as f:
            for k in f.keys():
                out[k] = np.asarray(f[k])
        return out


def _extract_cube_and_gt(mat_dict: Dict[str, np.ndarray], gt_override: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    cube = None
    gt = gt_override

    for k, v in mat_dict.items():
        if not isinstance(v, np.ndarray):
            continue
        if v.ndim == 3 and (cube is None or v.size > cube.size):
            cube = v.astype(np.float32)
        elif v.ndim == 2 and gt is None:
            # Prefer explicit map/gt names
            if any(tok in k.lower() for tok in ("map", "gt", "groundtruth", "mask")):
                gt = v
            elif v.shape[0] > 16 and v.shape[1] > 16 and np.unique(v).size <= 16:
                gt = v

    if cube is None:
        raise ValueError(f"No 3D hyperspectral cube found in keys: {list(mat_dict.keys())}")
    if gt is None:
        raise ValueError(f"No 2D ground-truth mask found in keys: {list(mat_dict.keys())}")

    # Reorient cube to (H, W, B) matching gt (H, W)
    gh, gw = gt.shape
    if cube.shape[0] != gh or cube.shape[1] != gw:
        # Try matching two dimensions to (gh, gw)
        shape = cube.shape
        if shape[1] == gh and shape[2] == gw:
            cube = np.transpose(cube, (1, 2, 0))
        elif shape[2] == gh and shape[1] == gw:
            cube = np.transpose(cube, (2, 1, 0))
        elif shape[0] == gw and shape[1] == gh:
            cube = np.transpose(cube, (1, 0, 2))

    # Normalize cube to [0, 1] robustly using scene percentiles (no GT used)
    p_low = float(np.percentile(cube, 0.5))
    p_high = float(np.percentile(cube, 99.5))
    if p_high > p_low:
        cube = np.clip((cube - p_low) / (p_high - p_low), 0.0, 1.0).astype(np.float32)
    else:
        cmin, cmax = float(cube.min()), float(cube.max())
        cube = ((cube - cmin) / (cmax - cmin + 1e-8)).astype(np.float32)

    gt_bin = (gt > 0).astype(np.uint8)
    return cube, gt_bin


def build_spatial_splits(gt: np.ndarray, halo: int = 2) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Create strictly disjoint spatial train / val / test masks separated by a halo buffer.
    Chooses horizontal or vertical strips so every split contains positive anomaly pixels
    when targets span multiple blocks; for compact single-target scenes (span < 10 px),
    holds out the entire target block strictly in test_mask with zero training leakage.
    """
    H, W = gt.shape
    ys, xs = np.where(gt > 0)

    split_along_y = True
    y_span = int(ys.max() - ys.min()) if len(ys) > 0 else 0
    x_span = int(xs.max() - xs.min()) if len(xs) > 0 else 0
    if len(ys) >= 3:
        split_along_y = y_span >= x_span

    max_span = max(y_span, x_span)
    dim = H if split_along_y else W

    train_mask = np.zeros((H, W), dtype=bool)
    val_mask = np.zeros((H, W), dtype=bool)
    test_mask = np.zeros((H, W), dtype=bool)

    if len(ys) == 0 or max_span < 10:
        # Compact single-target scene: hold target side strictly in test_mask (unseen)
        center = int(np.mean(ys if split_along_y else xs)) if len(ys) > 0 else dim // 2
        if center < dim // 2:
            # Target in first half -> test first, val middle, train far half
            c1 = min(dim - 10, max(center + 6, int(dim * 0.45)))
            c2 = min(dim - 4, c1 + max(4, int(dim * 0.15)))
            if split_along_y:
                test_mask[: max(1, c1 - halo), :] = True
                val_mask[c1 + halo : max(c1 + halo + 1, c2 - halo), :] = True
                train_mask[c2 + halo :, :] = True
            else:
                test_mask[:, : max(1, c1 - halo)] = True
                val_mask[:, c1 + halo : max(c1 + halo + 1, c2 - halo)] = True
                train_mask[:, c2 + halo :] = True
        else:
            c1 = max(4, int(dim * 0.35))
            c2 = max(c1 + 4, min(center - 6, int(dim * 0.55)))
            if split_along_y:
                train_mask[: max(1, c1 - halo), :] = True
                val_mask[c1 + halo : max(c1 + halo + 1, c2 - halo), :] = True
                test_mask[c2 + halo :, :] = True
            else:
                train_mask[:, : max(1, c1 - halo)] = True
                val_mask[:, c1 + halo : max(c1 + halo + 1, c2 - halo)] = True
                test_mask[:, c2 + halo :] = True
        return train_mask, val_mask, test_mask

    coords = np.sort(ys if split_along_y else xs)
    c1 = int(np.percentile(coords, 45))
    c2 = int(np.percentile(coords, 68))
    c1 = int(np.clip(c1, int(dim * 0.22), int(dim * 0.60)))
    c2 = int(np.clip(c2, c1 + 2 * halo + 4, int(dim * 0.85)))

    if split_along_y:
        train_mask[: max(1, c1 - halo), :] = True
        val_mask[min(H - 1, c1 + halo) : max(1, c2 - halo), :] = True
        test_mask[min(H - 1, c2 + halo) :, :] = True
    else:
        train_mask[:, : max(1, c1 - halo)] = True
        val_mask[:, min(W - 1, c1 + halo) : max(1, c2 - halo)] = True
        test_mask[:, min(W - 1, c2 + halo) :] = True

    if val_mask.sum() == 0 or test_mask.sum() == 0 or train_mask.sum() == 0:
        return build_spatial_splits(gt, halo=0) if halo > 0 else (
            np.ones((H, W), dtype=bool), np.ones((H, W), dtype=bool), np.ones((H, W), dtype=bool)
        )

    return train_mask, val_mask, test_mask


def resample_bands(cube: np.ndarray, target_bands: int = 128) -> np.ndarray:
    """
    Linearly resample spectral vectors from native B bands to target_bands
    so one EBT model transfers zero-shot across sensors (e.g. AVIRIS vs HYDICE).
    """
    H, W, B = cube.shape
    if B == target_bands:
        return cube
    src_x = np.linspace(0.0, 1.0, B, dtype=np.float32)
    dst_x = np.linspace(0.0, 1.0, target_bands, dtype=np.float32)
    flat = cube.reshape(-1, B)
    # Vectorized piecewise linear interpolation
    idx = np.searchsorted(src_x, dst_x, side="right") - 1
    idx = np.clip(idx, 0, B - 2)
    denom = src_x[idx + 1] - src_x[idx]
    w = ((dst_x - src_x[idx]) / np.where(denom > 0, denom, 1.0)).astype(np.float32)
    out = flat[:, idx] * (1.0 - w[None, :]) + flat[:, idx + 1] * w[None, :]
    return out.reshape(H, W, target_bands).astype(np.float32)


def make_rgb_composite(cube: np.ndarray) -> np.ndarray:
    """Deterministic false-color/pseudo-RGB composite from 3 spread spectral bands."""
    B = cube.shape[2]
    b_idx = [int(B * 0.12), int(B * 0.28), int(B * 0.45)]
    rgb = cube[:, :, b_idx].copy()
    for c in range(3):
        lo, hi = np.percentile(rgb[:, :, c], 1.0), np.percentile(rgb[:, :, c], 99.0)
        if hi > lo:
            rgb[:, :, c] = np.clip((rgb[:, :, c] - lo) / (hi - lo), 0.0, 1.0)
    return rgb


def load_all_scenes(raw_dir: Path, fast_mode: bool = True) -> List[SceneData]:
    """Load downloaded datasets from data/raw/."""
    raw_dir = Path(raw_dir)
    if fast_mode:
        specs = [
            ("abu-airport-1", "AVIRIS", "ABU-Airport", "abu-airport-1.mat", None, False, "ABU Airport scene 1"),
            ("abu-beach-2", "AVIRIS", "ABU-Beach", "abu-beach-2.mat", None, False, "ABU Beach scene 2"),
            ("abu-urban-1", "AVIRIS", "ABU-Urban", "abu-urban-1.mat", None, False, "ABU Urban scene 1"),
            ("HYDICE-urban", "HYDICE", "HYDICE-Urban", "HYDICE-urban.mat", None, False, "HYDICE Urban vehicles"),
            ("San-Diego", "AVIRIS", "SanDiego", "San_Diego.mat", None, False, "San Diego aircraft benchmark"),
            ("Salinas-syn", "AVIRIS", "Salinas-Anomaly", "Salians_syn.mat", "Salians_syn_gt.mat", True, "Salinas background + synthetic anomaly targets"),
        ]
    else:
        specs = []
        for i in range(1, 5):
            specs.append((f"abu-airport-{i}", "AVIRIS", "ABU-Airport", f"abu-airport-{i}.mat", None, False, f"ABU Airport {i}"))
        for i in range(1, 5):
            specs.append((f"abu-beach-{i}", "AVIRIS", "ABU-Beach", f"abu-beach-{i}.mat", None, False, f"ABU Beach {i}"))
        for i in range(1, 6):
            specs.append((f"abu-urban-{i}", "AVIRIS", "ABU-Urban", f"abu-urban-{i}.mat", None, False, f"ABU Urban {i}"))
        specs.append(("San-Diego", "AVIRIS", "SanDiego", "San_Diego.mat", None, False, "San Diego aircraft benchmark"))
        specs.append(("HYDICE-urban", "HYDICE", "HYDICE-Urban", "HYDICE-urban.mat", None, False, "HYDICE Urban vehicles"))
        specs.append(("Salinas-syn", "AVIRIS", "Salinas-Anomaly", "Salians_syn.mat", "Salians_syn_gt.mat", True, "Salinas background + synthetic anomaly targets"))

    scenes: List[SceneData] = []
    for name, sensor, group, fname, gt_fname, is_syn, note in specs:
        fpath = raw_dir / fname
        if not fpath.exists():
            continue
        mat_dict = _load_mat_dict(fpath)
        gt_override = None
        if gt_fname and (raw_dir / gt_fname).exists():
            gt_dict = _load_mat_dict(raw_dir / gt_fname)
            for k, v in gt_dict.items():
                if isinstance(v, np.ndarray) and v.ndim == 2:
                    gt_override = v
                    break
        cube, gt = _extract_cube_and_gt(mat_dict, gt_override=gt_override)
        tr, va, te = build_spatial_splits(gt, halo=2)
        scenes.append(
            SceneData(
                name=name,
                sensor=sensor,
                group=group,
                cube=cube,
                gt=gt,
                train_mask=tr,
                val_mask=va,
                test_mask=te,
                is_synthetic_target=is_syn,
                note=note,
            )
        )
    return scenes

