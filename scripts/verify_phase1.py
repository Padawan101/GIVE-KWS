#!/usr/bin/env python3
"""Verify Phase 1 raw-LMDB integrity.

Run from MISP-QEKS/:
    python3 scripts/verify_phase1.py [subset]

Randomly samples 100 pairs from each raw-LMDB and verifies:
  - All 7 keys per pair exist
  - wav bytes decodable by wave module
  - mp4 bytes decodable by PyAV
  - TextGrid bytes decodable as utf-8
  - label bytes parseable
"""
import io
import os
import sys
import wave
import random

import lmdb
import msgpack
import numpy as np

LMDB_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "local_data", "lmdb"
)
SAMPLE_N = 100
SUFFIXES = ["wav_anc", "wav_com", "mp4_anc", "mp4_com", "tg_anc", "tg_com", "label"]


def verify_wav(data):
    """Verify wav bytes can be decoded."""
    with wave.open(io.BytesIO(data), "rb") as wf:
        sr = wf.getframerate()
        n = wf.getnframes()
        sw = wf.getsampwidth()
        raw = wf.readframes(n)
    arr = np.frombuffer(raw, dtype=np.int16 if sw == 2 else np.int32)
    assert arr.shape[0] > 0, "empty audio"
    return sr, n, arr.shape


def verify_mp4(data):
    """Verify mp4 bytes can be decoded by PyAV."""
    import av

    container = av.open(io.BytesIO(data), format="mp4")
    count = 0
    for frame in container.decode(video=0):
        count += 1
    container.close()
    assert count > 0, "no video frames"
    return count


def verify_textgrid(data):
    """Verify TextGrid bytes are valid utf-8 and contain expected content."""
    text = data.decode("utf-8")
    assert "TextGrid" in text or "Object class" in text, "not a TextGrid file"
    return len(text)


def verify_label(data):
    """Verify label format: 'enrollment:WORD  query:WORD  label:0/1'."""
    text = data.decode("utf-8").strip()
    parts = text.split()
    assert len(parts) == 3, f"unexpected parts: {parts}"
    assert parts[0].startswith("enrollment:"), f"bad enrollment: {parts[0]}"
    assert parts[1].startswith("query:"), f"bad query: {parts[1]}"
    assert parts[2].startswith("label:"), f"bad label: {parts[2]}"
    label_val = int(parts[2].split(":", 1)[1])
    assert label_val in (0, 1), f"bad label value: {label_val}"
    return text


def verify_subset(subset):
    lmdb_path = os.path.join(LMDB_DIR, f"raw_{subset}")
    if not os.path.exists(lmdb_path):
        print(f"  SKIP: {lmdb_path} not found")
        return

    env = lmdb.open(lmdb_path, readonly=True, lock=False, subdir=True)
    with env.begin() as txn:
        keys_bytes = txn.get(b"__keys__")
        count_bytes = txn.get(b"__count__")

    if keys_bytes is None:
        print("  ERROR: __keys__ metadata missing")
        env.close()
        return

    all_keys = msgpack.unpackb(keys_bytes, raw=False)
    count = msgpack.unpackb(count_bytes) if count_bytes else "?"
    print(f"  Total pairs: {count} ({len(all_keys)} keys)")

    sample_keys = random.sample(all_keys, min(SAMPLE_N, len(all_keys)))
    n_ok = 0
    n_fail = 0

    for pair_id in sample_keys:
        try:
            with env.begin() as txn:
                for suffix in SUFFIXES:
                    key = f"{pair_id}:{suffix}".encode("ascii")
                    data = txn.get(key)
                    assert data is not None, f"missing key {key}"

                    if suffix.startswith("wav"):
                        verify_wav(data)
                    elif suffix.startswith("mp4"):
                        verify_mp4(data)
                    elif suffix.startswith("tg"):
                        verify_textgrid(data)
                    elif suffix == "label":
                        verify_label(data)
            n_ok += 1
        except Exception as e:
            n_fail += 1
            print(f"    FAIL {pair_id}: {e}")

    env.close()
    print(f"  Verified: {n_ok}/{n_ok + n_fail} OK")
    if n_fail > 0:
        print(f"  ⚠️  {n_fail} failures!")
    else:
        print(f"  ✅ All {n_ok} samples passed")


def main():
    subsets = sys.argv[1:] if len(sys.argv) > 1 else [
        "dev_seen", "dev_unseen", "eval_seen", "eval_unseen", "train"
    ]
    print("=" * 60)
    print("Verify Phase 1: Raw LMDB")
    print("=" * 60)

    for subset in subsets:
        print(f"\n{'─' * 60}")
        print(f"Subset: {subset}")
        print(f"{'─' * 60}")
        verify_subset(subset)

    print("\nDone.")


if __name__ == "__main__":
    main()
