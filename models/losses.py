"""Shared segmentation loss (BCE + Dice) and Dice metric. Used by training, every
unlearning method and the audit tools, so all of them measure the same thing."""
import torch
import torch.nn.functional as F


def dice_loss(logits, target, eps=1.0):
    p = torch.sigmoid(logits)
    dims = (1, 2, 3)
    inter = (p * target).sum(dims)
    union = p.sum(dims) + target.sum(dims)
    return 1 - ((2 * inter + eps) / (union + eps)).mean()


def seg_loss(logits, target):
    """BCE + Dice, averaged over the batch. Always computed in float32."""
    logits, target = logits.float(), target.float()
    return F.binary_cross_entropy_with_logits(logits, target) + dice_loss(logits, target)


def seg_loss_per_image(logits, target):
    """Per-image loss (shape [B]); used later for membership inference scores."""
    logits, target = logits.float(), target.float()
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none").mean((1, 2, 3))
    p = torch.sigmoid(logits)
    inter = (p * target).sum((1, 2, 3))
    union = p.sum((1, 2, 3)) + target.sum((1, 2, 3))
    return bce + 1 - (2 * inter + 1.0) / (union + 1.0)


@torch.no_grad()
def dice_per_image(logits, target, thr=0.5, eps=1e-6):
    """Hard Dice per image (shape [B]). An empty prediction on an empty mask scores 1."""
    pred = (torch.sigmoid(logits.float()) > thr).float()
    target = target.float()
    inter = (pred * target).sum((1, 2, 3))
    s = pred.sum((1, 2, 3)) + target.sum((1, 2, 3))
    return (2 * inter + eps) / (s + eps)
