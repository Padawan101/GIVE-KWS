#!/usr/bin/env python
"""
Lip ROI Extraction Preprocessing for MISP Dataset
==================================================
Offline step: run ONCE before build_misp_features.py to produce aligned
96×96 lip ROIs.  After this script finishes, set USE_LIP_ROI = True in
build_misp_features.py so the feature pipeline reads the pre-aligned ROIs
instead of raw mp4 (whole-frame resize).

Pipeline per mp4:
  1. Decode frames
  2. Detect 68-point face landmarks (face_alignment, GPU)
  3. Interpolate + temporally smooth landmarks
  4. For each frame:
       a. Compute similarity transform from eye centers → canonical position
       b. Warp frame to 256×256 aligned face
       c. Transform mouth landmarks (48-67) to aligned space → get mouth center
       d. Crop 96×96 around mouth center
  5. Save [T, 96, 96, 3] uint8 numpy to  <subset>/lip_roi/<name>.npy

Dependencies:
  pip install face-alignment opencv-python

Usage:
  python preprocess_lip_roi.py                        # process all subsets
  python preprocess_lip_roi.py --subsets eval_seen     # one subset only
  python preprocess_lip_roi.py --device cpu            # force CPU
"""

import os
import sys
import glob
import argparse
import numpy as np
import cv2
import av
from tqdm import tqdm

import torch
import face_alignment

# ============================================================
# Configuration
# ============================================================
DATASET_ROOT = "../dataset"
SUBSETS_DEFAULT = ["eval_seen", "eval_unseen", "train"]

ROI_SIZE = 96       # Output lip ROI spatial size (matches CNN_Resnet input)
ALIGN_SIZE = 256    # Intermediate aligned-face canvas size

# Reference eye positions in the 256×256 aligned space.
# These define the canonical face pose after alignment.
# Left/right eye centers → rotation + scale + translation are fully determined.
TARGET_LEFT_EYE  = np.array([90.0, 110.0], dtype=np.float32)
TARGET_RIGHT_EYE = np.array([166.0, 110.0], dtype=np.float32)

# Temporal smoothing half-window (frames).
SMOOTH_HALF_WINDOW = 6


# ============================================================
# Video decoding
# ============================================================
def read_video_frames(mp4_path):
    """Read all frames from mp4.  Returns [T, H, W, 3] uint8 RGB or None."""
    try:
        container = av.open(mp4_path)
    except Exception as e:
        print(f"  ERROR opening {mp4_path}: {e}")
        return None
    frames = []
    for frame in container.decode(video=0):
        frames.append(frame.to_ndarray(format='rgb24'))
    container.close()
    if len(frames) == 0:
        return None
    return np.stack(frames)


# ============================================================
# Landmark detection
# ============================================================
def detect_landmarks_all_frames(frames, fa):
    """Return list[T] of [68,2] float32 arrays; None for failed frames."""
    landmarks = []
    for frame in frames:
        preds = fa.get_landmarks(frame)
        if preds is not None and len(preds) > 0:
            landmarks.append(preds[0].astype(np.float32))
        else:
            landmarks.append(None)
    return landmarks


# ============================================================
# Landmark post-processing
# ============================================================
def interpolate_missing(landmarks):
    """Fill None entries via linear interpolation from nearest valid neighbours."""
    n = len(landmarks)
    valid = [i for i, lm in enumerate(landmarks) if lm is not None]
    if len(valid) == 0:
        return landmarks            # all None — caller handles fallback

    result = list(landmarks)
    for i in range(n):
        if result[i] is not None:
            continue

        # Nearest valid before / after
        prev_idx = next_idx = None
        for vi in valid:
            if vi <= i:
                prev_idx = vi
            if vi >= i and next_idx is None:
                next_idx = vi

        if prev_idx is not None and next_idx is not None and prev_idx != next_idx:
            alpha = (i - prev_idx) / (next_idx - prev_idx)
            result[i] = ((1 - alpha) * result[prev_idx]
                         + alpha * result[next_idx])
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
        smoothed.append(np.mean(buf, axis=0).astype(np.float32) if buf else landmarks[i])
    return smoothed


# ============================================================
# Alignment & cropping
# ============================================================
def _similarity_from_two_points(src, dst):
    """Compute 2×3 similarity matrix from exactly 2 point correspondences.

    Solves  [ a -b tx ]   where a = s·cosθ, b = s·sinθ
            [ b  a ty ]
    """
    # src, dst: [2, 2]  (two [x,y] points each)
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

    params = np.linalg.solve(A, b)          # [a, b, tx, ty]
    a, b_val, tx, ty = params

    M = np.array([
        [a, -b_val, tx],
        [b_val,  a, ty],
    ], dtype=np.float64)
    return M


def extract_lip_roi_frame(frame, landmarks, align_size=ALIGN_SIZE, roi_size=ROI_SIZE):
    """Align one frame and crop mouth ROI.

    Returns [roi_size, roi_size, 3] uint8.
    """
    # Eye centres (stable anchors — not affected by speech)
    left_eye  = landmarks[36:42].mean(axis=0)
    right_eye = landmarks[42:48].mean(axis=0)

    # Degenerate check (inter-ocular distance ≈ 0)
    iod = np.linalg.norm(right_eye - left_eye)
    if iod < 3.0:
        return _center_crop(frame, roi_size)

    # Similarity transform  detected eyes → canonical positions
    src = np.stack([left_eye, right_eye]).astype(np.float64)
    dst = np.stack([TARGET_LEFT_EYE, TARGET_RIGHT_EYE]).astype(np.float64)
    M = _similarity_from_two_points(src, dst)

    # Warp whole frame → aligned face canvas
    aligned = cv2.warpAffine(
        frame, M, (align_size, align_size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )

    # Transform mouth landmarks (48-67) to aligned space → find crop centre
    mouth_lms = landmarks[48:68].astype(np.float64)        # [20, 2]
    ones = np.ones((mouth_lms.shape[0], 1), dtype=np.float64)
    mouth_homo = np.hstack([mouth_lms, ones])               # [20, 3]
    mouth_aligned = (M @ mouth_homo.T).T                    # [20, 2]
    cx, cy = mouth_aligned.mean(axis=0)

    # Integer crop coordinates, clamped to canvas
    half = roi_size // 2
    x1 = int(round(cx)) - half
    y1 = int(round(cy)) - half
    x2 = x1 + roi_size
    y2 = y1 + roi_size

    # Shift into bounds if needed
    if x1 < 0:
        x1, x2 = 0, roi_size
    if y1 < 0:
        y1, y2 = 0, roi_size
    if x2 > align_size:
        x1, x2 = align_size - roi_size, align_size
    if y2 > align_size:
        y1, y2 = align_size - roi_size, align_size

    crop = aligned[y1:y2, x1:x2]

    # Safety: if crop shape still wrong (tiny face, extreme warp), resize
    if crop.shape[0] != roi_size or crop.shape[1] != roi_size:
        if crop.size == 0:
            return _center_crop(frame, roi_size)
        crop = cv2.resize(crop, (roi_size, roi_size), interpolation=cv2.INTER_LINEAR)

    return crop


def _center_crop(frame, size):
    """Fallback: square centre crop → resize."""
    h, w = frame.shape[:2]
    m = min(h, w)
    y1 = (h - m) // 2
    x1 = (w - m) // 2
    crop = frame[y1:y1 + m, x1:x1 + m]
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_LINEAR)


# ============================================================
# Per-video processing
# ============================================================
def process_video(mp4_path, fa):
    """Full pipeline for one video.

    Returns [T, ROI_SIZE, ROI_SIZE, 3] uint8  or  None on failure.
    """
    frames = read_video_frames(mp4_path)
    if frames is None:
        return None

    T = len(frames)

    # --- Landmark detection ---
    landmarks = detect_landmarks_all_frames(frames, fa)

    n_ok = sum(lm is not None for lm in landmarks)
    if n_ok == 0:
        tqdm.write(f"  ⚠ No face detected in {os.path.basename(mp4_path)}, using centre-crop fallback")
        return np.stack([_center_crop(f, ROI_SIZE) for f in frames])

    det_rate = n_ok / T
    if det_rate < 0.5:
        tqdm.write(f"  ⚠ Low detection rate {det_rate:.0%} in {os.path.basename(mp4_path)}")

    # --- Post-process landmarks ---
    landmarks = interpolate_missing(landmarks)
    landmarks = smooth_temporal(landmarks)

    # --- Crop each frame ---
    rois = []
    for t in range(T):
        if landmarks[t] is not None:
            roi = extract_lip_roi_frame(frames[t], landmarks[t])
        else:
            roi = _center_crop(frames[t], ROI_SIZE)
        rois.append(roi)

    return np.stack(rois)  # [T, 96, 96, 3] uint8


# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="MISP lip ROI extraction")
    parser.add_argument("--dataset-root", default=DATASET_ROOT)
    parser.add_argument("--subsets", nargs="+", default=SUBSETS_DEFAULT)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--roi-size", type=int, default=ROI_SIZE)
    args = parser.parse_args()

    print("=" * 60)
    print("Lip ROI Preprocessing for MISP Dataset")
    print(f"  device      = {args.device}")
    print(f"  roi_size    = {args.roi_size}")
    print(f"  dataset_root= {args.dataset_root}")
    print(f"  subsets     = {args.subsets}")
    print("=" * 60)

    # Initialise face-alignment model
    print("Loading face_alignment (FAN) …")
    fa = face_alignment.FaceAlignment(
        face_alignment.LandmarksType.TWO_D,
        device=args.device,
        face_detector='sfd',
    )

    for subset in args.subsets:
        mp4_dir = os.path.join(args.dataset_root, subset, "mp4")
        roi_dir = os.path.join(args.dataset_root, subset, "lip_roi")

        if not os.path.isdir(mp4_dir):
            print(f"\nSkip {subset}: {mp4_dir} not found")
            continue

        os.makedirs(roi_dir, exist_ok=True)
        mp4_files = sorted(glob.glob(os.path.join(mp4_dir, "*.mp4")))

        # --- Resume: skip already-processed ---
        to_do = []
        for p in mp4_files:
            out = os.path.join(roi_dir, os.path.splitext(os.path.basename(p))[0] + ".npy")
            if not os.path.exists(out):
                to_do.append(p)

        print(f"\n{'='*60}")
        print(f"Subset: {subset}")
        print(f"  Total mp4   : {len(mp4_files)}")
        print(f"  Already done: {len(mp4_files) - len(to_do)}")
        print(f"  To process  : {len(to_do)}")
        print(f"{'='*60}")

        n_fail = 0
        for mp4_path in tqdm(to_do, desc=subset):
            basename = os.path.splitext(os.path.basename(mp4_path))[0]
            out_path = os.path.join(roi_dir, f"{basename}.npy")
            try:
                rois = process_video(mp4_path, fa)
                if rois is not None:
                    np.save(out_path, rois)
                else:
                    n_fail += 1
            except Exception as e:
                n_fail += 1
                tqdm.write(f"  ❌ {basename}: {e}")

        done = len(to_do) - n_fail
        print(f"  ✅ {done}/{len(to_do)} succeeded, {n_fail} failed")

    print("\n✅ All subsets done.  Now set USE_LIP_ROI = True in build_misp_features.py")


if __name__ == "__main__":
    main()
