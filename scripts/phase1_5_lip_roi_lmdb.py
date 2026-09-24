#!/usr/bin/env python3
"""Phase 1.5: Extract aligned lip ROI from raw-LMDB → lip_roi-LMDB.

Run from MISP-QEKS/:
    python3 scripts/phase1_5_lip_roi_lmdb.py

Reads mp4 bytes from Phase 1 raw-LMDB, runs face alignment (FAN via
face_alignment lib), applies similarity-transform-based lip ROI
extraction, and writes aligned [T, 96, 96, 3] uint8 numpy arrays to
a sidecar lip_roi-LMDB.

This is an offline preprocessing step — run ONCE before Phase 2 with
USE_LIP_ROI=True.

Architecture:
  - Single-process, sequential: face_alignment is GPU-bound and not
    easily parallelised across workers.
  - Raw LMDB is opened readonly; lip_roi LMDB is opened for writing.
  - Batched LMDB commits every COMMIT_EVERY pairs.
  - Resume supported via __keys_partial__ / __keys__.

Key format in lip_roi LMDB:
    b'{pair_id}:lip_anc'  →  msgpack'd numpy [T, 96, 96, 3] uint8
    b'{pair_id}:lip_com'  →  msgpack'd numpy [T, 96, 96, 3] uint8
Metadata:
    b'__keys__'           →  msgpack list of completed pair_ids
    b'__count__'          →  msgpack int
    b'__subset__'         →  utf-8 string
"""
import io
import os
import sys
import argparse
import numpy as np
import cv2
import av
from tqdm import tqdm

import torch
# Disable dynamo compilation globally to avoid face_alignment compilation errors
import torch._dynamo
torch._dynamo.config.disable = True

import lmdb
import msgpack
import msgpack_numpy

import face_alignment

msgpack_numpy.patch()

# ============================================================
# Configuration
# ============================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
OUTPUT_DIR = os.path.join(REPO_ROOT, "local_data")

SUBSETS = ["dev_seen", "dev_unseen"]

ROI_SIZE = 96       # Output lip ROI spatial size
ALIGN_SIZE = 256    # Intermediate aligned-face canvas

# Reference eye positions in 256×256 aligned space
TARGET_LEFT_EYE  = np.array([90.0, 110.0], dtype=np.float32)
TARGET_RIGHT_EYE = np.array([166.0, 110.0], dtype=np.float32)

SMOOTH_HALF_WINDOW = 1
COMMIT_EVERY = 500
MAP_SIZE = 2000 * 1024 ** 3  # 2 TB virtual address space per subset (Train is large!)
MAX_PAIRS = None            # Set to small int for debug


# ============================================================
# Video decoding from bytes
# ============================================================
def decode_mp4_bytes(mp4_bytes):
    """Decode mp4 bytes → [T, H, W, 3] uint8 RGB numpy, or None."""
    try:
        container = av.open(io.BytesIO(mp4_bytes), format="mp4")
        frames = []
        for frame in container.decode(video=0):
            frames.append(frame.to_ndarray(format="rgb24"))
        container.close()
        if len(frames) == 0:
            return None
        return np.stack(frames)
    except Exception as e:
        tqdm.write(f"  ERROR decoding mp4: {e}")
        return None


# ============================================================
# Landmark detection
# ============================================================
def detect_landmarks_all_frames(frames, fa, step=4):
    """Return list[T] of [68,2] float32 arrays; None for failed frames.
    Predicts every `step` frames and leaves the rest as None to be interpolated.
    """
    T = len(frames)
    frames_sub = frames[::step]
    
    # Convert to torch tensor [T_sub, 3, H, W] for batch processing
    frames_t = torch.from_numpy(frames_sub).permute(0, 3, 1, 2)
    
    # Run batch inference on subset
    preds = fa.get_landmarks_from_batch(frames_t)
    
    landmarks = [None] * T
    if preds is None:
        return landmarks
        
    for i, p in enumerate(preds):
        idx = i * step
        if p is not None and len(p) > 0:
            # get_landmarks_from_batch concatenates faces, so first face is p[:68]
            landmarks[idx] = p[:68].astype(np.float32)
            
    return landmarks


# ============================================================
# Landmark post-processing
# ============================================================
def interpolate_missing(landmarks):
    """Fill None entries via linear interpolation from nearest valid neighbours."""
    n = len(landmarks)
    valid = [i for i, lm in enumerate(landmarks) if lm is not None]
    if len(valid) == 0:
        return landmarks

    result = list(landmarks)
    for i in range(n):
        if result[i] is not None:
            continue
        prev_idx = next_idx = None
        for vi in valid:
            if vi <= i:
                prev_idx = vi
            if vi >= i and next_idx is None:
                next_idx = vi
        if prev_idx is not None and next_idx is not None and prev_idx != next_idx:
            alpha = (i - prev_idx) / (next_idx - prev_idx)
            result[i] = (1 - alpha) * result[prev_idx] + alpha * result[next_idx]
        elif prev_idx is not None:
            result[i] = result[prev_idx].copy()
        elif next_idx is not None:
            result[i] = result[next_idx].copy()
    return result


def smooth_temporal(landmarks, half_w=SMOOTH_HALF_WINDOW):
    """Moving-average smoothing to reduce per-frame jitter."""
    n = len(landmarks)
    smoothed = []
    for i in range(n):
        if landmarks[i] is None:
            smoothed.append(None)
            continue
        buf = []
        for j in range(max(0, i - half_w), min(n, i + half_w + 1)):
            if landmarks[j] is not None:
                buf.append(landmarks[j])
        smoothed.append(
            np.mean(buf, axis=0).astype(np.float32) if buf else landmarks[i]
        )
    return smoothed


# ============================================================
# Alignment & cropping
# ============================================================
def _similarity_from_two_points(src, dst):
    """Compute 2×3 similarity matrix from exactly 2 point correspondences."""
    x1, y1 = src[0]
    x2, y2 = src[1]
    u1, v1 = dst[0]
    u2, v2 = dst[1]

    A = np.array([
        [x1, -y1, 1, 0],
        [y1,  x1, 0, 1],
        [x2, -y2, 1, 0],
        [y2,  x2, 0, 1],
    ], dtype=np.float64)
    b = np.array([u1, v1, u2, v2], dtype=np.float64)
    params = np.linalg.solve(A, b)
    a, b_val, tx, ty = params
    return np.array([
        [a, -b_val, tx],
        [b_val,  a, ty],
    ], dtype=np.float64)


def _center_crop(frame, size):
    """Fallback: square centre crop → resize."""
    h, w = frame.shape[:2]
    m = min(h, w)
    y1 = (h - m) // 2
    x1 = (w - m) // 2
    crop = frame[y1:y1 + m, x1:x1 + m]
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_LINEAR)


def extract_lip_roi_frame(frame, landmarks, align_size=ALIGN_SIZE, roi_size=ROI_SIZE):
    """Align one frame and crop mouth ROI → [roi_size, roi_size, 3] uint8."""
    left_eye  = landmarks[36:42].mean(axis=0)
    right_eye = landmarks[42:48].mean(axis=0)

    iod = np.linalg.norm(right_eye - left_eye)
    if iod < 3.0:
        return _center_crop(frame, roi_size)

    src = np.stack([left_eye, right_eye]).astype(np.float64)
    dst = np.stack([TARGET_LEFT_EYE, TARGET_RIGHT_EYE]).astype(np.float64)
    M = _similarity_from_two_points(src, dst)

    aligned = cv2.warpAffine(
        frame, M, (align_size, align_size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )

    mouth_lms = landmarks[48:68].astype(np.float64)
    ones = np.ones((mouth_lms.shape[0], 1), dtype=np.float64)
    mouth_homo = np.hstack([mouth_lms, ones])
    mouth_aligned = (M @ mouth_homo.T).T
    cx, cy = mouth_aligned.mean(axis=0)

    half = roi_size // 2
    x1 = int(round(cx)) - half
    y1 = int(round(cy)) - half
    x2 = x1 + roi_size
    y2 = y1 + roi_size

    if x1 < 0:
        x1, x2 = 0, roi_size
    if y1 < 0:
        y1, y2 = 0, roi_size
    if x2 > align_size:
        x1, x2 = align_size - roi_size, align_size
    if y2 > align_size:
        y1, y2 = align_size - roi_size, align_size

    crop = aligned[y1:y2, x1:x2]
    if crop.shape[0] != roi_size or crop.shape[1] != roi_size:
        if crop.size == 0:
            return _center_crop(frame, roi_size)
        crop = cv2.resize(crop, (roi_size, roi_size), interpolation=cv2.INTER_LINEAR)

    return crop


def process_video_bytes(mp4_bytes, fa, roi_size=ROI_SIZE):
    """Full pipeline for one video (from bytes).

    Returns [T, roi_size, roi_size, 3] uint8 or None.
    """
    frames = decode_mp4_bytes(mp4_bytes)
    if frames is None:
        return None

    T = len(frames)

    landmarks = detect_landmarks_all_frames(frames, fa)
    n_ok = sum(lm is not None for lm in landmarks)

    if n_ok == 0:
        return np.stack([_center_crop(f, roi_size) for f in frames]), 0.0

    landmarks = interpolate_missing(landmarks)
    landmarks = smooth_temporal(landmarks)

    rois = []
    for t in range(T):
        if landmarks[t] is not None:
            roi = extract_lip_roi_frame(frames[t], landmarks[t], roi_size=roi_size)
        else:
            roi = _center_crop(frames[t], roi_size)
        rois.append(roi)

    return np.stack(rois), float(n_ok) / float(T)


# ============================================================
# Resume: read existing keys from lip_roi LMDB
# ============================================================
def _read_done_keys(lmdb_path):
    """Read completed pair_ids from existing lip_roi LMDB."""
    done = set()
    if not os.path.exists(os.path.join(lmdb_path, "data.mdb")):
        return done
    try:
        env = lmdb.open(lmdb_path, readonly=True, lock=False, subdir=True)
        with env.begin() as txn:
            keys_bytes = txn.get(b"__keys__") or txn.get(b"__keys_partial__")
            if keys_bytes:
                done = set(msgpack.unpackb(keys_bytes, raw=False))
        env.close()
    except Exception as e:
        print(f"  WARNING: cannot read existing LMDB ({e}), starting fresh")
    return done


# ============================================================
# Main processing
# ============================================================
def process_subset(subset, fa, save_debug=False):
    raw_lmdb_path = os.path.join(OUTPUT_DIR, "lmdb", f"raw_{subset}")
    roi_lmdb_path = os.path.join(OUTPUT_DIR, "lmdb", f"lip_roi_{subset}")

    if not os.path.exists(raw_lmdb_path):
        print(f"  SKIP: raw LMDB not found at {raw_lmdb_path}")
        return

    # Read pair_ids from raw LMDB
    raw_env = lmdb.open(raw_lmdb_path, readonly=True, lock=False, subdir=True)
    with raw_env.begin() as txn:
        pair_ids = msgpack.unpackb(txn.get(b"__keys__"), raw=False)
    print(f"  Total pairs in raw LMDB: {len(pair_ids):,}")

    if MAX_PAIRS is not None:
        pair_ids = pair_ids[:MAX_PAIRS]
        print(f"  Limited to {MAX_PAIRS} pairs (debug)")

    # Resume
    os.makedirs(roi_lmdb_path, exist_ok=True)
    done_keys = _read_done_keys(roi_lmdb_path)
    remaining = [pid for pid in pair_ids if pid not in done_keys]
    if done_keys:
        print(f"  Resume: {len(done_keys):,} done, {len(remaining):,} remaining")

    if not remaining:
        print("  All pairs already processed!")
        raw_env.close()
        return

    # Open lip_roi LMDB for writing
    roi_env = lmdb.open(
        roi_lmdb_path, map_size=MAP_SIZE, subdir=True,
        meminit=False, writemap=False,
    )
    roi_txn = roi_env.begin(write=True)
    keys_list = list(done_keys)  # carry over for resume

    # Keep raw LMDB open for reading
    raw_txn = raw_env.begin(write=False, buffers=True)

    n_written = 0
    n_failed = 0
    n_debug_saved = 0

    debug_dir = os.path.join(OUTPUT_DIR, "debug_roi")
    if save_debug:
        os.makedirs(debug_dir, exist_ok=True)

    for pair_id in tqdm(remaining, desc=f"Phase1.5 {subset}", ncols=100):
        try:
            # Read mp4 bytes from raw LMDB
            mp4_anc_key = f"{pair_id}:mp4_anc".encode("ascii")
            mp4_com_key = f"{pair_id}:mp4_com".encode("ascii")

            mp4_anc_val = raw_txn.get(mp4_anc_key)
            mp4_com_val = raw_txn.get(mp4_com_key)

            if mp4_anc_val is None or mp4_com_val is None:
                tqdm.write(f"  ⚠ {pair_id}: missing mp4 key(s), skipping")
                n_failed += 1
                continue

            mp4_anc_bytes = bytes(mp4_anc_val)
            mp4_com_bytes = bytes(mp4_com_val)

            # Process both videos
            res_anc = process_video_bytes(mp4_anc_bytes, fa)
            res_com = process_video_bytes(mp4_com_bytes, fa)

            if res_anc is None or res_com is None:
                tqdm.write(f"  ⚠ {pair_id}: video decode failed, skipping")
                n_failed += 1
                continue
                
            lip_anc, ratio_anc = res_anc
            lip_com, ratio_com = res_com
                
            # Debug save logic (save first 5 pairs)
            if save_debug and n_debug_saved < 5:
                # Save first 10 frames of anc and com as images
                for t in range(min(10, lip_anc.shape[0])):
                    # Convert RGB to BGR for cv2
                    anc_bgr = cv2.cvtColor(lip_anc[t], cv2.COLOR_RGB2BGR)
                    cv2.imwrite(os.path.join(debug_dir, f"{pair_id}_anc_t{t:02d}.jpg"), anc_bgr)
                for t in range(min(10, lip_com.shape[0])):
                    com_bgr = cv2.cvtColor(lip_com[t], cv2.COLOR_RGB2BGR)
                    cv2.imwrite(os.path.join(debug_dir, f"{pair_id}_com_t{t:02d}.jpg"), com_bgr)
                n_debug_saved += 1

            # Write to lip_roi LMDB
            anc_packed = msgpack.packb(lip_anc, use_bin_type=True)
            com_packed = msgpack.packb(lip_com, use_bin_type=True)
            
            roi_txn.put(f"{pair_id}:lip_anc".encode("ascii"), anc_packed)
            roi_txn.put(f"{pair_id}:lip_com".encode("ascii"), com_packed)
            
            # Save the landmark success ratios
            roi_txn.put(f"{pair_id}:ok_ratio_anc".encode("ascii"), msgpack.packb(ratio_anc))
            roi_txn.put(f"{pair_id}:ok_ratio_com".encode("ascii"), msgpack.packb(ratio_com))

            keys_list.append(pair_id)
            n_written += 1

            # Periodic commit
            if n_written % COMMIT_EVERY == 0:
                roi_txn.put(
                    b"__keys_partial__",
                    msgpack.packb(keys_list, use_bin_type=True),
                )
                roi_txn.commit()
                roi_txn = roi_env.begin(write=True)
                tqdm.write(f"  Committed {n_written:,} pairs ({n_failed} failed)")

        except Exception as e:
            n_failed += 1
            tqdm.write(f"  ❌ {pair_id}: {e}")
            if "MapFullError" in str(type(e)):
                tqdm.write("  🛑 MapFullError detected! Aborting to prevent cascade.")
                break
            
            # If an LMDB error happened, the transaction is marked aborted.
            # We must abort and start a new one to prevent MDB_BAD_TXN cascading.
            try:
                roi_txn.abort()
                roi_txn = roi_env.begin(write=True)
            except Exception as reset_e:
                tqdm.write(f"  ❌ Failed to reset transaction: {reset_e}")
            continue

    # Final commit with metadata
    try:
        roi_txn.put(b"__keys__", msgpack.packb(keys_list, use_bin_type=True))
        roi_txn.put(b"__count__", msgpack.packb(len(keys_list)))
        roi_txn.put(b"__subset__", subset.encode("utf-8"))
        roi_txn.commit()
    except lmdb.Error as e:
        print(f"  ⚠️  Final commit failed: {e}")

    roi_env.close()
    raw_env.close()

    print(f"  ✅ Written: {n_written:,}  |  Failed: {n_failed:,}")
    print(f"  Output: {roi_lmdb_path}")


def main():
    parser = argparse.ArgumentParser(description="Phase 1.5: Lip ROI extraction to LMDB")
    parser.add_argument("--subsets", nargs="+", default=SUBSETS,
                        help="Subsets to process")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-pairs", type=int, default=None,
                        help="Limit pairs per subset (debug)")
    parser.add_argument("--save-debug-images", action="store_true",
                        help="Save extracted lip ROI images for visual inspection")
    args = parser.parse_args()

    global MAX_PAIRS
    MAX_PAIRS = args.max_pairs

    print("=" * 60)
    print("Phase 1.5: Raw LMDB → Lip ROI LMDB")
    print("=" * 60)
    print(f"  Device   : {args.device}")
    print(f"  Subsets  : {args.subsets}")
    print(f"  Output   : {OUTPUT_DIR}/lmdb/lip_roi_*")
    print(f"  Save Dbg : {args.save_debug_images}")
    print()

    # Initialise face-alignment model (once, reuse across subsets)
    print("Loading face_alignment (FAN) …")
    fa = face_alignment.FaceAlignment(
        face_alignment.LandmarksType.TWO_D,
        device=args.device,
        face_detector="sfd",
    )
    print("  FAN loaded ✅")

    for subset in args.subsets:
        print(f"\n{'─' * 60}")
        print(f"Subset: {subset}")
        print(f"{'─' * 60}")
        process_subset(subset, fa, save_debug=args.save_debug_images)

    print("\n" + "=" * 60)
    print("Phase 1.5 complete!")
    print("Next: run  python3 scripts/phase2_raw_to_feature_lmdb.py  (with USE_LIP_ROI=True)")
    print("=" * 60)


if __name__ == "__main__":
    main()
