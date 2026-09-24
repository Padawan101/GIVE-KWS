import os
import sys

# Pre-load whatever train.py loads to avoid the deform_conv2d crash
import torch
from model.tva_model import TVA_KWS_PLCL_AVmask

model = TVA_KWS_PLCL_AVmask()

from collections import defaultdict
groups = defaultdict(lambda: [0, 0])
for name, p in model.named_parameters():
    prefix = name.split('.')[0]
    if p.requires_grad:
        groups[prefix][0] += p.numel()
    else:
        groups[prefix][1] += p.numel()

print("=" * 60)
print("[PARAM_AUDIT] requires_grad summary")
print("=" * 60)
for prefix in sorted(groups):
    t, f = groups[prefix]
    total = t + f
    pct_frozen = f / total * 100 if total > 0 else 0
    flag = "  ⚠️ ALL FROZEN" if t == 0 else ("  ⚠️ PARTIALLY FROZEN" if f > 0 else "")
    print(f"  {prefix:30s} trainable={t:>12,}  frozen={f:>12,}  ({pct_frozen:.1f}% frozen){flag}")
print("=" * 60)
