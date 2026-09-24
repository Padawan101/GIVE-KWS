#!/usr/bin/env python3
"""Step 0: Verify AV-HuBERT loads and produces correct output shape.

Run from MISP-QEKS/:
    python3 scripts/test_avhubert_load.py

Expected output:
    ✅ Checkpoint loaded successfully
    ✅ Output shape: torch.Size([1, T', 1024])  (T' ≈ 25 for 25-frame input)
"""
import sys
import os
import torch

# ── Paths ──
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
AVHUBERT_ROOT = os.path.join(REPO_ROOT, "..", "av_hubert")
AVHUBERT_PATH = os.path.join(AVHUBERT_ROOT, "avhubert")
AVHUBERT_CKPT = os.path.join(REPO_ROOT, "..", "large_vox_iter5.pt")

# AV-HuBERT requires its module path on sys.path for fairseq to find
# the registered model/task classes.
sys.path.insert(0, AVHUBERT_PATH)

# ── Monkey-patch Python 3.12 dataclass strictness for fairseq/hydra compat ──
import dataclasses

_orig_get_field = dataclasses._get_field

def _patched_get_field(cls, a_name, a_type, *args, **kwargs):
    # Python 3.12 _get_field checks if the default is mutable and raises ValueError.
    # To bypass it cleanly without breaking hydra/fairseq's internal checks,
    # we temporarily hide the default by setting it to MISSING during the check.
    val = getattr(cls, a_name, dataclasses.MISSING)
    is_field = isinstance(val, dataclasses.Field)
    
    orig_default = dataclasses.MISSING
    if is_field:
        orig_default = val.default
        if orig_default is not dataclasses.MISSING:
            val.default = dataclasses.MISSING
    else:
        orig_default = val
        if orig_default is not dataclasses.MISSING:
            delattr(cls, a_name)
            
    # Call original _get_field (it will see MISSING and skip mutability check)
    f = _orig_get_field(cls, a_name, a_type, *args, **kwargs)
    
    # Restore defaults
    f.default = orig_default
    if is_field:
        val.default = orig_default
    else:
        if orig_default is not dataclasses.MISSING:
            setattr(cls, a_name, orig_default)
            
    return f

dataclasses._get_field = _patched_get_field

import fairseq
import hubert_pretraining  # noqa: F401 — registers task 'av_hubert_pretraining'
import hubert  # noqa: F401 — registers model 'av_hubert'

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"AV-HuBERT path : {AVHUBERT_PATH}")
print(f"Checkpoint      : {AVHUBERT_CKPT}")
print(f"Device          : {device}")

# ── Load checkpoint ──
print("\nLoading AV-HuBERT checkpoint...")
import torch
_orig_torch_load = torch.load
def _patched_torch_load(*args, **kwargs):
    if 'weights_only' not in kwargs:
        kwargs['weights_only'] = False
    return _orig_torch_load(*args, **kwargs)
torch.load = _patched_torch_load

ckpt = torch.load(AVHUBERT_CKPT, map_location='cpu')

models, cfg, task = fairseq.checkpoint_utils.load_model_ensemble_and_task(
    [AVHUBERT_CKPT]
)
torch.load = _orig_torch_load  # restore

model = models[0].eval().to(device)
print("✅ Checkpoint loaded successfully")

# ── Print model config summary ──
encoder_embed_dim = cfg.model.encoder_embed_dim
encoder_layers = cfg.model.encoder_layers
print(f"   encoder_embed_dim : {encoder_embed_dim}")
print(f"   encoder_layers    : {encoder_layers}")
print(f"   modality_fuse     : {cfg.model.modality_fuse}")

# ── Dummy forward (video-only) ──
# AV-HuBERT expects: video = [B, 1, T, 88, 88] (grayscale, aligned lip ROI)
T_frames = 25  # 1 second at 25fps
dummy_video = torch.randn(1, 1, T_frames, 88, 88).to(device)

print(f"\nRunning forward pass with dummy video: {dummy_video.shape}")
with torch.no_grad():
    feature, padding_mask = model.extract_finetune(
        source={"video": dummy_video, "audio": None},
        padding_mask=None,
        output_layer=None,
    )

print(f"✅ Output shape: {feature.shape}")
print(f"   (expected: [1, ~{T_frames}, {encoder_embed_dim}])")

# ── Verify dimensions ──
B, T_out, D = feature.shape
assert B == 1, f"Batch size mismatch: {B}"
assert D == encoder_embed_dim, f"Dim mismatch: {D} != {encoder_embed_dim}"
print(f"   T_in={T_frames} → T_out={T_out}  (ratio: {T_frames/T_out:.2f})")

# ── Also test with different T to understand frame rate mapping ──
for t in [10, 50, 75]:
    dummy = torch.randn(1, 1, t, 88, 88).to(device)
    with torch.no_grad():
        feat, _ = model.extract_finetune(
            source={"video": dummy, "audio": None},
            padding_mask=None,
            output_layer=None,
        )
    print(f"   T_in={t:3d} → T_out={feat.shape[1]:3d}")

print("\n✅ All checks passed! AV-HuBERT is ready for Phase 2 integration.")
