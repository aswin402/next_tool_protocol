"""Laya-inspired RLCD (Reinforcement Learning for Calibrated Decisions) loss & metrics.

Combines strictly proper scoring rules (Log-Score + Brier Score) with hard-negative
pairwise sibling margin and Cactus Intelligence Laddering auxiliary supervision.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .architecture import ModelOutput


def rlcd_calibrated_bce_brier(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor | None = None,
    pos_weight: float = 2.0,
    brier_weight: float = 1.5,
    logit_noise_std: float = 0.0,
) -> torch.Tensor:
    """Strictly proper scoring rule: weighted log-score + Brier squared error.

    Optional zero-mean Gaussian exploration noise during training (from Laya RLCD)
    regularizes logits against overconfident calibration collapse.
    """
    if logit_noise_std > 0.0 and logits.requires_grad:
        logits = logits + torch.randn_like(logits) * logit_noise_std

    pw = torch.tensor(pos_weight, device=logits.device, dtype=logits.dtype)
    bce = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pw, reduction="none")
    probs = torch.sigmoid(logits)
    brier = (probs - targets).pow(2)
    loss = bce + brier_weight * brier

    if mask is not None:
        m = mask.to(loss.dtype)
        return (loss * m).sum() / m.sum().clamp(min=1.0)
    return loss.mean()


def pairwise_sibling_margin_loss(
    tool_logits: torch.Tensor,
    tool_targets: torch.Tensor,
    tool_mask: torch.Tensor,
    margin: float = 1.5,
) -> torch.Tensor:
    """Pushes every positive tool logit above hard-negative sibling logits by `margin`."""
    # [B, K, 1] - [B, 1, K] -> pairwise diffs (pos - neg)
    pos_m = (tool_targets > 0.5) & tool_mask
    neg_m = (tool_targets <= 0.5) & tool_mask
    pair_mask = pos_m.unsqueeze(2) & neg_m.unsqueeze(1)  # [B, K, K]
    if not pair_mask.any():
        return tool_logits.new_zeros(())
    diff = tool_logits.unsqueeze(2) - tool_logits.unsqueeze(1)
    hinge = F.relu(margin - diff)
    m = pair_mask.to(hinge.dtype)
    return (hinge * m).sum() / m.sum().clamp(min=1.0)


def compute_rlcd_loss(
    out: ModelOutput,
    tool_targets: torch.Tensor,    # [B, K] float {0, 1}
    tool_mask: torch.Tensor,       # [B, K] bool
    abstain_target: torch.Tensor,  # [B] float {0, 1}
    guard_target: torch.Tensor,    # [B] float {0, 1}
    mode_target: torch.Tensor,     # [B] long {0..3}
    logit_noise_std: float = 0.05,
) -> tuple[torch.Tensor, dict[str, float]]:
    l_tool = rlcd_calibrated_bce_brier(
        out.tool_logits,
        tool_targets,
        mask=tool_mask,
        pos_weight=3.0,
        brier_weight=1.5,
        logit_noise_std=logit_noise_std,
    )
    l_margin = pairwise_sibling_margin_loss(out.tool_logits, tool_targets, tool_mask, margin=1.6)
    l_abs = rlcd_calibrated_bce_brier(
        out.abstain_logit,
        abstain_target,
        pos_weight=1.5,
        brier_weight=2.0,
        logit_noise_std=logit_noise_std,
    )
    l_guard = rlcd_calibrated_bce_brier(
        out.guard_logit,
        guard_target,
        pos_weight=2.0,
        brier_weight=1.0,
        logit_noise_std=0.0,
    )
    l_mode = F.cross_entropy(out.mode_logits, mode_target, label_smoothing=0.05)

    total = l_tool + 0.65 * l_margin + 0.85 * l_abs + 0.45 * l_guard + 0.25 * l_mode

    l_ladder_val = 0.0
    if out.ladder_tool_logits is not None and out.ladder_abstain_logit is not None:
        lt = rlcd_calibrated_bce_brier(
            out.ladder_tool_logits, tool_targets, mask=tool_mask, pos_weight=3.0, brier_weight=1.2
        )
        la = rlcd_calibrated_bce_brier(
            out.ladder_abstain_logit, abstain_target, pos_weight=1.5, brier_weight=1.5
        )
        l_ladder = 0.30 * (lt + 0.7 * la)
        total = total + l_ladder
        l_ladder_val = float(l_ladder.detach().item())

    stats = {
        "total": float(total.detach().item()),
        "tool": float(l_tool.detach().item()),
        "margin": float(l_margin.detach().item()),
        "abstain": float(l_abs.detach().item()),
        "guard": float(l_guard.detach().item()),
        "mode": float(l_mode.detach().item()),
        "ladder": l_ladder_val,
    }
    return total, stats


def listwise_kl_distill_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    tool_mask: torch.Tensor,
    active_mask: torch.Tensor,
    temperature: float = 2.0,
) -> torch.Tensor:
    """Listwise KL divergence distilling a cross-encoder teacher's ranking across K candidates."""
    if not active_mask.any():
        return student_logits.sum() * 0.0
    s = student_logits[active_mask].float().masked_fill(~tool_mask[active_mask], -1e4)
    t = teacher_logits[active_mask].float().masked_fill(~tool_mask[active_mask], -1e4)
    p_t = F.softmax(t / temperature, dim=-1)
    log_p_s = F.log_softmax(s / temperature, dim=-1)
    kl = (p_t * (p_t.clamp(min=1e-8).log() - log_p_s)).sum(dim=-1).mean()
    return kl * (temperature * temperature)


def abstain_coupling_loss(
    tool_logits: torch.Tensor,
    tool_mask: torch.Tensor,
    abstain_target: torch.Tensor,
) -> torch.Tensor:
    """Couples max(tool_logits) with abstain_target so abstentions suppress all K tools."""
    max_tl = tool_logits.float().masked_fill(~tool_mask, -1e4).max(dim=-1).values
    return F.binary_cross_entropy_with_logits(-max_tl, abstain_target.float())


@torch.no_grad()
def expected_calibration_error(probs: torch.Tensor, targets: torch.Tensor, n_bins: int = 10) -> float:
    """Computes Expected Calibration Error (ECE) over flattened valid predictions."""
    if probs.numel() == 0:
        return 0.0
    p = probs.detach().float().cpu()
    y = targets.detach().float().cpu()
    ece = 0.0
    n = float(p.numel())
    for i in range(n_bins):
        lo = i / n_bins
        hi = (i + 1) / n_bins
        m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        cnt = int(m.sum().item())
        if cnt > 0:
            acc = float(y[m].mean().item())
            conf = float(p[m].mean().item())
            ece += (cnt / n) * abs(acc - conf)
    return ece
