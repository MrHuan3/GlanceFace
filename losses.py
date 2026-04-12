import torch.nn.functional as F
import torch
import math


def js_divergence_from_logits(logits: torch.Tensor, soft_target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    pred = F.softmax(logits, dim=-1)  # (B, 2)
    target = soft_target / (soft_target.sum(dim=-1, keepdim=True) + eps)

    m = 0.5 * (pred + target)
    js = 0.5 * (
        (target * (torch.log(target + eps) - torch.log(m + eps))).sum(dim=-1) +
        (pred   * (torch.log(pred   + eps) - torch.log(m + eps))).sum(dim=-1)
    )
    return js

def vote_entropy_useful_loss(
    logits: torch.Tensor,
    soft_target: torch.Tensor,
    useful_weight: torch.Tensor,
    vote_num: torch.Tensor,
    alpha: float = 1.0,
    beta: float = 1.0,
    lambda_margin: float = 0.5,
    gamma: float = 1.5,
    eps: float = 1e-8
) -> torch.Tensor:
    target = soft_target / (soft_target.sum(dim=-1, keepdim=True) + eps)
    vote_weight = torch.log1p(vote_num.float())
    vote_weight = vote_weight / (vote_weight.mean() + eps)
    target_entropy = -(target * torch.log(target + eps)).sum(dim=-1)
    entropy_weight = 1.0 - target_entropy / math.log(2.0)
    final_weight = useful_weight.float() * (vote_weight ** alpha) * (entropy_weight ** beta)  # (B,)
    js = js_divergence_from_logits(logits, target, eps=eps)
    pred_pos = F.softmax(logits, dim=-1)[:, 1]
    target_pos = target[:, 1]
    margin = torch.abs(pred_pos - target_pos).pow(gamma)
    base_loss = js + lambda_margin * margin
    loss = (base_loss * final_weight).sum() / (final_weight.sum() + eps)
    return loss

