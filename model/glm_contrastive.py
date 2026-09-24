"""
Direction A: Phoneme-level supervised contrastive loss for MAM alignment.

Replaces the fixed-target MSE in glm_loss with a relative constraint:
positive pairs are batch-internal same-phoneme instances (cross-modal),
negative pairs are different-phoneme instances.

References:
  - MAM_Alignment_Improvement_Spec_v1.md §A.1
  - SCaLa (arXiv:2110.04187)
  - Existing codebase pattern: clap_phn.ContrastiveLoss_mask
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PhonemeContrastiveLoss(nn.Module):
    """Multi-positive supervised contrastive loss at phoneme granularity.

    Args:
        temperature: softmax temperature (default 0.1, matching PLCL).
    """

    def __init__(self, temperature=0.1):
        super().__init__()
        self.temperature = temperature

    def forward(self, features, phone_labels, modality_ids=None):
        """
        Args:
            features:     [N, D] — phoneme-pooled embeddings (audio + video mixed).
            phone_labels: [N]    — integer phoneme class IDs (from p2idx).
            modality_ids: [N]    — 0=audio, 1=video (optional; for cross-modal monitoring).

        Returns:
            loss:           scalar contrastive loss.
            skip_ratio:     fraction of valid anchors that were skipped (no positives).
                            -1.0 if N_valid < 2 (no valid phonemes at all).
            entropy:        mean entropy of the contrastive probability distribution.
            xmodal_ratio:   fraction of positive pairs that are cross-modal.
                            0.0 if modality_ids is None or no positives.
        """
        device = features.device
        N = features.shape[0]

        # ---- Filter out padding (phone_label == 0) ----
        valid_mask = phone_labels != 0
        features = features[valid_mask]
        phone_labels = phone_labels[valid_mask]
        if modality_ids is not None:
            modality_ids = modality_ids[valid_mask]
        N_valid = features.shape[0]

        if N_valid < 2:
            zero = torch.tensor(0.0, device=device, requires_grad=True)
            return zero, -1.0, 0.0, 0.0  # -1.0 distinguishes "no valid phonemes"

        # ---- Cosine similarity matrix ----
        embeds = F.normalize(features, dim=1)                        # [N_valid, D]
        logits = torch.matmul(embeds, embeds.T) / self.temperature   # [N_valid, N_valid]

        # ---- Positive / negative masks ----
        labels_eq = phone_labels.unsqueeze(0) == phone_labels.unsqueeze(1)  # [N, N]
        # Exclude self from positives
        self_mask = torch.eye(N_valid, dtype=torch.bool, device=device)
        pos_mask = labels_eq & ~self_mask   # same phoneme, different instance

        # ---- Identify anchors with at least one positive ----
        has_pos = pos_mask.any(dim=1)       # [N_valid]
        n_has_pos = has_pos.sum().item()
        skip_ratio = 1.0 - (n_has_pos / N_valid) if N_valid > 0 else 1.0

        if n_has_pos == 0:
            zero = torch.tensor(0.0, device=device, requires_grad=True)
            return zero, 1.0, 0.0, 0.0

        # ---- Cross-modal positive ratio ----
        xmodal_ratio = 0.0
        if modality_ids is not None:
            mod_differs = modality_ids.unsqueeze(0) != modality_ids.unsqueeze(1)  # [N, N]
            xmodal_pos = (pos_mask & mod_differs).sum().item()
            total_pos = pos_mask.sum().item()
            xmodal_ratio = xmodal_pos / total_pos if total_pos > 0 else 0.0

        # ---- Mask out self-similarity (set diagonal to -inf) ----
        logits = logits.masked_fill(self_mask, -float('inf'))

        # ---- Multi-positive InfoNCE ----
        # For each anchor i with positives:
        #   L_i = -log( sum_pos exp(sim/tau) / sum_all exp(sim/tau) )
        # where "all" = positives + negatives (excluding self).

        # Only compute for anchors that have positives
        anchor_logits = logits[has_pos]             # [n_has_pos, N_valid]
        anchor_pos = pos_mask[has_pos]              # [n_has_pos, N_valid]

        # Numerator: sum of exp(logits) over positive positions
        pos_logits = anchor_logits.masked_fill(~anchor_pos, -float('inf'))
        log_pos_sum = torch.logsumexp(pos_logits, dim=1)    # [n_has_pos]

        # Denominator: sum of exp(logits) over all non-self positions
        log_all_sum = torch.logsumexp(anchor_logits, dim=1)  # [n_has_pos]

        # Loss = -log(pos_sum / all_sum) = -(log_pos_sum - log_all_sum)
        per_anchor_loss = -(log_pos_sum - log_all_sum)
        loss = per_anchor_loss.mean()

        # ---- Entropy of contrastive probability distribution ----
        probs = F.softmax(anchor_logits, dim=1)              # [n_has_pos, N_valid]
        log_probs = torch.log(probs.clamp(min=1e-8))
        entropy = -(probs * log_probs).sum(dim=1).mean().item()

        return loss, skip_ratio, entropy, xmodal_ratio
