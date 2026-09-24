#!/usr/bin/env python3
"""Phase 2: Extract AV-HuBERT features from lip ROI.

Run from MISP-QEKS/:
    python3 scripts/phase2_avhubert_video.py

Reads lip_roi-LMDB ([T, 96, 96, 3] uint8), preprocesses for AV-HuBERT
(grayscale, 88x88 center crop, normalize), passes through AV-HuBERT, and writes
1024-d feature arrays to an **independent** LMDB at local_data/lmdb_avhubert/:
    b'{pair_id}:anc_vide_fea'
    b'{pair_id}:com_vide_fea'
"""
import os
import sys
import lmdb
import msgpack
import msgpack_numpy
import numpy as np
import cv2
import torch
from tqdm import tqdm

msgpack_numpy.patch()

import argparse

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
AVHUBERT_ROOT = os.path.join(REPO_ROOT, "..", "av_hubert")
AVHUBERT_PATH = os.path.join(AVHUBERT_ROOT, "avhubert")


sys.path.insert(0, AVHUBERT_PATH)

# ── Monkey-patch Python 3.12 dataclass strictness for fairseq/hydra compat ──
import dataclasses
_orig_get_field = dataclasses._get_field
def _patched_get_field(cls, a_name, a_type, *args, **kwargs):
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
    f = _orig_get_field(cls, a_name, a_type, *args, **kwargs)
    f.default = orig_default
    if is_field:
        val.default = orig_default
    else:
        if orig_default is not dataclasses.MISSING:
            setattr(cls, a_name, orig_default)
    return f
dataclasses._get_field = _patched_get_field

import fairseq
old_argv = sys.argv
sys.argv = ['']
import hubert_pretraining  # noqa: F401
import hubert  # noqa: F401
sys.argv = old_argv

# ── Patch torch.load for PyTorch 2.6 security restriction ──
_orig_torch_load = torch.load
def _patched_torch_load(*args, **kwargs):
    if 'weights_only' not in kwargs:
        kwargs['weights_only'] = False
    return _orig_torch_load(*args, **kwargs)
torch.load = _patched_torch_load

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_avhubert(ckpt_path):
    print(f"Loading AV-HuBERT from {ckpt_path} onto {device}...")
    models, cfg, task = fairseq.checkpoint_utils.load_model_ensemble_and_task([ckpt_path])
    model = models[0].eval().to(device)
    print("AV-HuBERT loaded successfully.")
    return model

def preprocess_lip_roi(rgb_frames):
    """
    Convert [T, 96, 96, 3] uint8 RGB array to [T, 88, 88] normalized grayscale float array.
    """
    if rgb_frames.ndim != 4 or rgb_frames.shape[-1] != 3:
        raise ValueError(f"Expected [T, H, W, 3] uint8 RGB array, got {rgb_frames.shape}")
        
    T = rgb_frames.shape[0]
    gray_frames = np.empty((T, 96, 96), dtype=np.float32)
    for i in range(T):
        gray = cv2.cvtColor(rgb_frames[i], cv2.COLOR_RGB2GRAY)
        gray_frames[i] = gray.astype(np.float32) / 255.0
        
    # Center crop 88x88
    gray_frames = gray_frames[:, 4:92, 4:92]
    
    # Normalize with AV-HuBERT's expected stats
    gray_frames = (gray_frames - 0.421) / 0.165
    return gray_frames

@torch.no_grad()
def extract_avhubert_features(model, gray_frames, feat_dim=1024):
    """
    gray_frames: [T, 88, 88] float32 numpy array
    Returns: [T, feat_dim] float32 numpy array
    """
    T = gray_frames.shape[0]
    if T == 0:
        # We don't know the exact dim here, but subsequent downstream pads anyway. Return empty feat_dim as placeholder.
        return np.zeros((0, feat_dim), dtype=np.float32)
        
    # AV-HuBERT expects [B, 1, T, 88, 88]
    x = torch.from_numpy(gray_frames).unsqueeze(0).unsqueeze(0).to(device)
    
    with torch.cuda.amp.autocast():
        feature, _ = model.extract_finetune(
            source={'video': x, 'audio': None},
            padding_mask=None,
            output_layer=None
        )
    # feature is [1, T, feat_dim]
    return feature.squeeze(0).cpu().numpy().astype(np.float32)

COMMIT_EVERY = 200

def process_subset(subset, model, out_lmdb_dir, feat_dim=1024):
    OUTPUT_DIR = os.path.join(REPO_ROOT, "local_data")
    roi_lmdb_path = os.path.join(OUTPUT_DIR, "lmdb", f"lip_roi_{subset}")
    tgt_lmdb_path = os.path.join(out_lmdb_dir, f"features_{subset}")
    
    if not os.path.exists(roi_lmdb_path):
        print(f"\nSkipping {subset}, ROI LMDB not found at {roi_lmdb_path}")
        return
        
    print(f"\n================ Processing subset: {subset} ================")
    
    env_roi = lmdb.open(roi_lmdb_path, readonly=True, lock=False)
    os.makedirs(os.path.dirname(tgt_lmdb_path), exist_ok=True)
    env_tgt = lmdb.open(tgt_lmdb_path, map_size=2000 * 1024**3)
    
    # ── 讀 ROI 來源的 pair_ids ──
    with env_roi.begin() as txn_roi:
        keys_bin = txn_roi.get(b'__keys__')
        if keys_bin is not None:
            pair_ids = msgpack.unpackb(keys_bin)
        else:
            all_keys = [k.decode('utf-8') for k, _ in txn_roi.cursor() if b':' in k]
            pair_ids = sorted(list(set([k.split(':')[0] for k in all_keys])))
            
    print(f"Found {len(pair_ids)} pairs in {subset}.")
    
    # ── 必修2: 開場先讀既有 __keys__，resume 時不遺失舊清單 ──
    with env_tgt.begin() as txn:
        old_keys_bin = txn.get(b'__keys__')
    done_set = set(msgpack.unpackb(old_keys_bin)) if old_keys_bin else set()
    print(f"Already completed: {len(done_set)} pairs (will skip).")
    
    n_new = 0
    n_skip_empty = 0
    n_skip_missing = 0
    write_buf = []  # (key_bytes, value_bytes) pairs for batch commit
    
    for pair_id in tqdm(pair_ids, desc=subset):
        # 已處理過的直接跳過（done_set 已包含它們）
        if pair_id in done_set:
            continue
            
        key_anc_avh = f"{pair_id}:anc_vide_fea".encode('utf-8')
        key_com_avh = f"{pair_id}:com_vide_fea".encode('utf-8')
                
        with env_roi.begin() as txn_roi:
            anc_roi_bin = txn_roi.get(f"{pair_id}:lip_anc".encode('utf-8'))
            com_roi_bin = txn_roi.get(f"{pair_id}:lip_com".encode('utf-8'))
            
        def process_roi_bin(roi_bin):
            if roi_bin is None:
                return np.zeros((0, feat_dim), dtype=np.float32)
            roi = msgpack.unpackb(roi_bin, object_hook=msgpack_numpy.decode)
            if roi.shape[0] == 0:
                return np.zeros((0, feat_dim), dtype=np.float32)
            gray = preprocess_lip_roi(roi)
            return extract_avhubert_features(model, gray, feat_dim=feat_dim)

        anc_fea = process_roi_bin(anc_roi_bin)
        com_fea = process_roi_bin(com_roi_bin)
        
        # 3. Buffer for batch commit
        write_buf.append((key_anc_avh, msgpack.packb(anc_fea, default=msgpack_numpy.encode)))
        write_buf.append((key_com_avh, msgpack.packb(com_fea, default=msgpack_numpy.encode)))
        done_set.add(pair_id)
        n_new += 1
        
        # 批次 commit（減少 txn 開銷）
        if n_new % COMMIT_EVERY == 0:
            with env_tgt.begin(write=True) as txn_tgt:
                for k, v in write_buf:
                    txn_tgt.put(k, v)
                # 每批都更新 __keys__，crash 後也不會丟太多
                txn_tgt.put(b'__keys__', msgpack.packb(sorted(done_set)))
            write_buf.clear()
    
    # 寫入剩餘的 buffer + 最終 __keys__
    if write_buf:
        with env_tgt.begin(write=True) as txn_tgt:
            for k, v in write_buf:
                txn_tgt.put(k, v)
            txn_tgt.put(b'__keys__', msgpack.packb(sorted(done_set)))
        write_buf.clear()
    
    print(f"  New: {n_new}")
    print(f"  Total completed: {len(done_set)}")
            
    env_roi.close()
    env_tgt.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt_path', type=str, default=os.path.join(REPO_ROOT, "..", "base_vox_iter5.pt"))
    parser.add_argument('--out_lmdb_dir', type=str, default=os.path.join(REPO_ROOT, "local_data", "lmdb_avhubert_base"))
    parser.add_argument('--feat_dim', type=int, default=768, help='Feature dimension: 1024 for large, 768 for base')
    parser.add_argument('--subsets', type=str, default='dev_seen,dev_unseen', help='Comma-separated subsets to process')
    args = parser.parse_args()

    print("Starting Phase 2: AV-HuBERT Offline Feature Extraction...")
    model = load_avhubert(args.ckpt_path)
    
    subsets_to_process = [s.strip() for s in args.subsets.split(',')]
    for subset in subsets_to_process:
        process_subset(subset, model, args.out_lmdb_dir, feat_dim=args.feat_dim)
        
    print(f"\nPhase 2 Complete! AV-HuBERT features are stored in {args.out_lmdb_dir}.")
