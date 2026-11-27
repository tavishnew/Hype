"""
Contrastive Training for Energy-Based Transformer (Stage 2).
Strict spatial split discipline: loss is computed ONLY over pixels inside train_mask
and validated ONLY over pixels inside val_mask.
"""

import copy
from typing import Dict, List
import torch
import torch.nn as nn
import torch.nn.functional as F

from data import resample_bands


def _make_plausible_wrong_mask(gt_t: torch.Tensor, S_t: torch.Tensor, mask_t: torch.Tensor) -> torch.Tensor:
    B, _, H, W = gt_t.shape
    shift_y = int(max(4, H // 8))
    shift_x = int(max(4, W // 8))
    shifted = torch.roll(gt_t, shifts=(shift_y, shift_x), dims=(2, 3))
    bg_high = (S_t > torch.quantile(S_t, 0.85)) & (gt_t < 0.5)
    neg = torch.clamp(shifted * (1.0 - gt_t) + bg_high.float() * 0.7, 0.0, 1.0)
    return torch.where(mask_t, neg, gt_t)


def _make_random_flip_mask(gt_t: torch.Tensor, mask_t: torch.Tensor, flip_prob: float = 0.08) -> torch.Tensor:
    flips = (torch.rand_like(gt_t) < flip_prob).float()
    neg = torch.abs(gt_t - flips)
    return torch.where(mask_t, neg, gt_t)


def _make_adversarial_mask(
    model: nn.Module,
    spec_emb: torch.Tensor,
    spatial_logits: torch.Tensor,
    gt_t: torch.Tensor,
    mask_t: torch.Tensor,
    steps: int = 2,
    eps: float = 0.15,
) -> torch.Tensor:
    base = torch.clamp(gt_t + 0.1 * torch.randn_like(gt_t), 0.0, 1.0)
    adv = base.detach().clone().requires_grad_(True)
    for _ in range(steps):
        e_adv, _ = model.forward_energy(spec_emb.detach(), spatial_logits.detach(), adv)
        wrongness = F.binary_cross_entropy(torch.clamp(adv, 1e-4, 1 - 1e-4), 1.0 - gt_t)
        loss_adv = e_adv.mean() + 0.5 * wrongness
        grad = torch.autograd.grad(loss_adv, adv, retain_graph=False)[0]
        with torch.no_grad():
            step = adv - eps * grad.sign()
            adv = torch.where(mask_t, torch.clamp(step, 0.0, 1.0), gt_t).detach().requires_grad_(True)
    return adv.detach()


def _prep_scene_tensors(scene_entry: dict, device: torch.device, target_bands: int = 128):
    cube_res = resample_bands(scene_entry["cube"], target_bands=target_bands)
    cube_t = torch.from_numpy(cube_res).permute(2, 0, 1).unsqueeze(0).to(device)
    S_t = torch.from_numpy(scene_entry["S_map"]).unsqueeze(0).unsqueeze(0).to(device)
    A0_t = torch.from_numpy(scene_entry["A0_binary"]).float().unsqueeze(0).unsqueeze(0).to(device)
    gt_t = torch.from_numpy(scene_entry["gt"]).float().unsqueeze(0).unsqueeze(0).to(device)
    tr_t = torch.from_numpy(scene_entry["train_mask"]).unsqueeze(0).unsqueeze(0).to(device)
    va_t = torch.from_numpy(scene_entry["val_mask"]).unsqueeze(0).unsqueeze(0).to(device)
    return cube_t, S_t, A0_t, gt_t, tr_t, va_t


def train_ebt(
    model: nn.Module,
    scene_entries: List[dict],
    device: torch.device,
    epochs: int = 25,
    lr: float = 5e-4,
    margin: float = 0.05,
    patience: int = 6,
    use_lrsr: bool = True,
    use_spectral: bool = True,
    use_spatial: bool = True,
    use_prior: bool = True,
    target_bands: int = 128,
) -> Dict:
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    prepped = [_prep_scene_tensors(se, device, target_bands=target_bands) for se in scene_entries]

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_e_pos": [],
        "train_e_neg": [],
        "val_e_pos": [],
        "val_e_neg": [],
        "best_epoch": 0,
    }

    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0

    for ep in range(epochs):
        model.train()
        ep_tr_loss, ep_tr_pos, ep_tr_neg = 0.0, 0.0, 0.0

        for cube_t, S_t, A0_t, gt_t, tr_t, _ in prepped:
            optimizer.zero_grad()

            # Candidate mask during training includes train positives + Stage 1 candidates
            # so prototypes receive gradients from true anomaly spectra inside train_mask ONLY
            if use_lrsr:
                train_cand = (A0_t > 0.5) | ((gt_t > 0.5) & tr_t)
            else:
                train_cand = None

            spec_emb, spatial_logits = model.encode_context(cube_t, S_t, candidate_mask=train_cand)

            neg1 = _make_random_flip_mask(gt_t, tr_t, flip_prob=0.10)
            neg2 = _make_adversarial_mask(model, spec_emb, spatial_logits, gt_t, tr_t)
            neg3 = _make_plausible_wrong_mask(gt_t, S_t, tr_t)

            e_pos, _ = model.forward_energy(
                spec_emb, spatial_logits, gt_t,
                use_spectral=use_spectral, use_spatial=use_spatial, use_prior=use_prior,
                region_mask=tr_t,
            )
            losses_neg = []
            e_negs = []
            for neg_map in (neg1, neg2, neg3):
                en, _ = model.forward_energy(
                    spec_emb, spatial_logits, neg_map,
                    use_spectral=use_spectral, use_spatial=use_spatial, use_prior=use_prior,
                    region_mask=tr_t,
                )
                e_negs.append(en)
                losses_neg.append(F.relu(margin + e_pos - en).mean())

            contrastive_loss = sum(losses_neg) / len(losses_neg)

            aux_loss = torch.tensor(0.0, device=device)
            if use_spatial:
                pos_weight = torch.tensor([10.0], device=device)
                bce_sp = F.binary_cross_entropy_with_logits(
                    spatial_logits[tr_t], gt_t[tr_t], pos_weight=pos_weight
                )
                aux_loss = aux_loss + 0.5 * bce_sp
            if use_spectral:
                z = F.normalize(spec_emb, dim=1)
                p = F.normalize(model.energy_fn.prototypes, dim=1)
                sim = torch.einsum("bdhw,kd->bkhw", z, p)
                max_sim, _ = torch.max(sim, dim=1, keepdim=True)
                tau_s = torch.tanh(model.energy_fn.raw_spec_thresh) * 0.4 + 0.35
                spec_logit = (max_sim - tau_s) * 5.0
                pos_weight_s = torch.tensor([10.0], device=device)
                bce_spec = F.binary_cross_entropy_with_logits(
                    spec_logit[tr_t], gt_t[tr_t], pos_weight=pos_weight_s
                )
                aux_loss = aux_loss + 0.5 * bce_spec

            loss = contrastive_loss + 0.25 * e_pos.mean() + aux_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            ep_tr_loss += float(loss.item())
            ep_tr_pos += float(e_pos.mean().item())
            ep_tr_neg += float(sum(x.mean().item() for x in e_negs) / len(e_negs))

        scheduler.step()

        # Validation pass strictly on val_mask pixels (no GT used in candidate mask!)
        model.eval()
        ep_va_loss, ep_va_pos, ep_va_neg = 0.0, 0.0, 0.0
        with torch.no_grad():
            for cube_t, S_t, A0_t, gt_t, _, va_t in prepped:
                cand = A0_t if use_lrsr else None
                spec_emb, spatial_logits = model.encode_context(cube_t, S_t, candidate_mask=cand)
                e_pos, _ = model.forward_energy(
                    spec_emb, spatial_logits, gt_t,
                    use_spectral=use_spectral, use_spatial=use_spatial, use_prior=use_prior,
                    region_mask=va_t,
                )
                neg_val = _make_plausible_wrong_mask(gt_t, S_t, va_t)
                e_neg, _ = model.forward_energy(
                    spec_emb, spatial_logits, neg_val,
                    use_spectral=use_spectral, use_spatial=use_spatial, use_prior=use_prior,
                    region_mask=va_t,
                )
                val_c = F.relu(margin + e_pos - e_neg).mean()
                aux_v = 0.0
                if use_spatial and va_t.any():
                    aux_v += float(F.binary_cross_entropy_with_logits(spatial_logits[va_t], gt_t[va_t]).item())
                if use_spectral and va_t.any():
                    z = F.normalize(spec_emb, dim=1)
                    p = F.normalize(model.energy_fn.prototypes, dim=1)
                    max_sim, _ = torch.max(torch.einsum("bdhw,kd->bkhw", z, p), dim=1, keepdim=True)
                    tau_s = torch.tanh(model.energy_fn.raw_spec_thresh) * 0.4 + 0.35
                    aux_v += float(F.binary_cross_entropy_with_logits((max_sim[va_t] - tau_s) * 5.0, gt_t[va_t]).item())
                ep_va_loss += float(val_c.item()) + 0.25 * aux_v
                ep_va_pos += float(e_pos.mean().item())
                ep_va_neg += float(e_neg.mean().item())

        n_sc = max(1, len(prepped))
        tr_l, va_l = ep_tr_loss / n_sc, ep_va_loss / n_sc
        history["train_loss"].append(round(tr_l, 5))
        history["val_loss"].append(round(va_l, 5))
        history["train_e_pos"].append(round(ep_tr_pos / n_sc, 5))
        history["train_e_neg"].append(round(ep_tr_neg / n_sc, 5))
        history["val_e_pos"].append(round(ep_va_pos / n_sc, 5))
        history["val_e_neg"].append(round(ep_va_neg / n_sc, 5))

        if va_l < best_val_loss - 1e-4:
            best_val_loss = va_l
            best_state = copy.deepcopy(model.state_dict())
            history["best_epoch"] = ep + 1
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience and ep >= 6:
                break

    model.load_state_dict(best_state)
    return history
