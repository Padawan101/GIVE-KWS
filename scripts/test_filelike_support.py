#!/usr/bin/env python3
"""Phase 0: Verify that wave, PyAV, and praatio support file-like objects.

Run this script from MISP-QEKS/:
    python3 scripts/test_filelike_support.py

It reads ONE sample from a dataset zip and tests:
  1. wave.open(BytesIO) — should work (stdlib)
  2. av.open(BytesIO)   — should work (PyAV)
  3. praatio openTextgrid from string — may need fallback

If any test FAILS, report the error before proceeding with Phase 1/2.
"""
import io
import os
import sys
import wave
import zipfile
import tempfile

import numpy as np

# ---------------------------------------------------------------------------
# Config — adjust if your zip is elsewhere
# ---------------------------------------------------------------------------
DATASET_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "dataset")
# Use the smallest zip for quick testing
ZIP_CANDIDATES = ["dev_seen.zip", "eval_seen.zip", "train.zip"]


def find_zip():
    for name in ZIP_CANDIDATES:
        path = os.path.join(DATASET_DIR, name)
        if os.path.exists(path):
            return path
    print(f"ERROR: No zip found in {DATASET_DIR}")
    sys.exit(1)


def pick_one_pair(zip_path):
    """Return a pair_id from the zip's label/ directory."""
    with zipfile.ZipFile(zip_path, "r") as z:
        for name in z.namelist():
            if name.startswith("label/") and name.endswith(".txt"):
                return os.path.basename(name)[:-4]  # strip .txt
    print("ERROR: No label/*.txt found in zip")
    sys.exit(1)


def main():
    zip_path = find_zip()
    pair_id = pick_one_pair(zip_path)
    print(f"Using zip : {zip_path}")
    print(f"Using pair: {pair_id}")
    print()

    z = zipfile.ZipFile(zip_path, "r")

    # ------------------------------------------------------------------
    # Test 1: wave.open(BytesIO)
    # ------------------------------------------------------------------
    print("=" * 60)
    print("Test 1: wave.open(BytesIO)")
    try:
        wav_bytes = z.read(f"wav/{pair_id}_enroll.wav")
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            sr = wf.getframerate()
            n_frames = wf.getnframes()
            sw = wf.getsampwidth()
            raw = wf.readframes(n_frames)
        arr = np.frombuffer(raw, dtype=np.int16 if sw == 2 else np.int32)
        print(f"  ✅ PASS — sr={sr}, frames={n_frames}, shape={arr.shape}")
    except Exception as e:
        print(f"  ❌ FAIL — {e}")
    print()

    # ------------------------------------------------------------------
    # Test 2: av.open(BytesIO)
    # ------------------------------------------------------------------
    print("=" * 60)
    print("Test 2: av.open(BytesIO)")
    try:
        import av

        mp4_bytes = z.read(f"mp4/{pair_id}_enroll.mp4")
        container = av.open(io.BytesIO(mp4_bytes), format="mp4")
        frames = []
        for frame in container.decode(video=0):
            frames.append(frame.to_ndarray(format="rgb24"))
        container.close()
        vframes = np.stack(frames)
        print(f"  ✅ PASS — video shape={vframes.shape} (T, H, W, 3)")
    except Exception as e:
        print(f"  ❌ FAIL — {e}")
    print()

    # ------------------------------------------------------------------
    # Test 3a: praatio openTextgrid(StringIO) — ideal approach
    # ------------------------------------------------------------------
    print("=" * 60)
    print("Test 3a: praatio openTextgrid(StringIO)")
    tg_str = z.read(f"fa/{pair_id}_enroll.TextGrid").decode("utf-8")
    try:
        from praatio import textgrid

        tg = textgrid.openTextgrid(io.StringIO(tg_str), includeEmptyIntervals=True)
        print(f"  ✅ PASS — tiers: {tg.tierNames}, maxTime={tg.maxTimestamp}")
        STRINGIO_WORKS = True
    except Exception as e:
        print(f"  ❌ FAIL — {e}")
        STRINGIO_WORKS = False
    print()

    # ------------------------------------------------------------------
    # Test 3b: praatio via tempfile fallback
    # ------------------------------------------------------------------
    print("=" * 60)
    print("Test 3b: praatio openTextgrid(tempfile) — fallback")
    try:
        from praatio import textgrid

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".TextGrid", delete=False
        ) as f:
            f.write(tg_str)
            tmp_path = f.name
        tg = textgrid.openTextgrid(tmp_path, includeEmptyIntervals=True)
        os.unlink(tmp_path)
        print(f"  ✅ PASS — tiers: {tg.tierNames}, maxTime={tg.maxTimestamp}")
    except Exception as e:
        print(f"  ❌ FAIL — {e}")
        os.unlink(tmp_path)
    print()

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print("=" * 60)
    print("Summary")
    print("=" * 60)
    if STRINGIO_WORKS:
        print("  praatio supports StringIO → use direct parsing (fast path)")
    else:
        print("  praatio does NOT support StringIO → use tempfile fallback")
        print("  (fadata.py _load_textgrid will use tempfile approach)")
    print()
    print("If Tests 1 & 2 passed, you can proceed with Phase 1 & Phase 2.")

    z.close()


if __name__ == "__main__":
    main()
