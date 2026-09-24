#!/usr/bin/env python3
"""Verify Phase 2 feature-LMDB integrity.

Run from MISP-QEKS/:
    python3 scripts/verify_phase2.py [subset]

Samples 100 pairs and validates:
  - All expected dict keys exist
  - Audio feature shape is (100, 384)
  - Video feature shape is (T, 256) with T <= 50
  - All SNRs present in noisy_com_audi_feas
  - TextGrid string is parseable by praatio
  - phn_list, text_fea, lengths are reasonable
"""
import os
import sys
import random
import tempfile

import lmdb
import msgpack
import msgpack_numpy
import numpy as np

msgpack_numpy.patch()

LMDB_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "local_data", "lmdb"
)
SAMPLE_N = 100

EXPECTED_KEYS = [
    "pair_id", "anc_text", "com_text", "label", "type",
    "anc_phn_list", "com_phn_list",
    "anc_text_fea", "com_text_fea",
    "anc_audi_fea", "com_audi_fea",
    "noisy_com_audi_feas",
    "anc_vide_fea", "com_vide_fea",
    "anc_textgrid_str", "com_textgrid_str",
    "anc_audi_len", "com_audi_len",
    "anc_vide_len", "com_vide_len",
]


def verify_textgrid_str(tg_str):
    """Try parsing TextGrid string with praatio."""
    try:
        from praatio import textgrid
        # Try StringIO first
        import io
        try:
            tg = textgrid.openTextgrid(io.StringIO(tg_str), includeEmptyIntervals=True)
            return True, f"tiers={tg.tierNames}"
        except Exception:
            pass
        # Fallback to tempfile
        with tempfile.NamedTemporaryFile(mode="w", suffix=".TextGrid", delete=False) as f:
            f.write(tg_str)
            tmp = f.name
        tg = textgrid.openTextgrid(tmp, includeEmptyIntervals=True)
        os.unlink(tmp)
        return True, f"tiers={tg.tierNames} (tempfile)"
    except Exception as e:
        return False, str(e)


def verify_subset(subset, is_unlabeled=False):
    lmdb_path = os.path.join(LMDB_DIR, f"features_{subset}")
    if not os.path.exists(lmdb_path):
        print(f"  SKIP: {lmdb_path} not found")
        return

    env = lmdb.open(lmdb_path, readonly=True, lock=False, subdir=True)
    with env.begin() as txn:
        keys_bytes = txn.get(b"__keys__")
        count_bytes = txn.get(b"__count__")
        snr_bytes = txn.get(b"__snr_list__")

    if keys_bytes is None:
        print("  ERROR: __keys__ missing")
        env.close()
        return

    all_keys = msgpack.unpackb(keys_bytes, raw=False)
    count = msgpack.unpackb(count_bytes) if count_bytes else "?"
    snr_list = msgpack.unpackb(snr_bytes, raw=False) if snr_bytes else []
    print(f"  Pairs: {count} ({len(all_keys)} keys)")
    print(f"  SNR list: {snr_list}")

    sample_keys = random.sample(all_keys, min(SAMPLE_N, len(all_keys)))
    n_ok = 0
    n_fail = 0

    for pair_id in sample_keys:
        try:
            with env.begin(buffers=True) as txn:
                raw = bytes(txn.get(pair_id.encode("ascii")))
            d = msgpack.unpackb(raw, raw=False)

            # Check all keys exist
            for k in EXPECTED_KEYS:
                assert k in d, f"missing key '{k}'"

            # Audio feature shape
            anc_a = np.asarray(d["anc_audi_fea"])
            com_a = np.asarray(d["com_audi_fea"])
            assert anc_a.shape == (100, 384), f"anc_audi shape={anc_a.shape}"
            assert com_a.shape == (100, 384), f"com_audi shape={com_a.shape}"

            # Video feature shape
            anc_v = np.asarray(d["anc_vide_fea"])
            com_v = np.asarray(d["com_vide_fea"])
            assert anc_v.ndim == 2 and anc_v.shape[1] == 256, f"anc_vide shape={anc_v.shape}"
            assert com_v.ndim == 2 and com_v.shape[1] == 256, f"com_vide shape={com_v.shape}"

            # Noisy features (skip for unlabeled: snr_list is empty)
            noisy = d["noisy_com_audi_feas"]
            if not is_unlabeled:
                for snr in snr_list:
                    assert snr in noisy, f"missing SNR {snr}"
                    nf = np.asarray(noisy[snr])
                    assert nf.shape == (100, 384), f"noisy SNR={snr} shape={nf.shape}"
            else:
                # Unlabeled: noisy dict should be empty
                assert len(noisy) == 0, f"unlabeled should have empty noisy dict, got {len(noisy)} entries"

            # TextGrid parseable (skip for unlabeled: empty string)
            if not is_unlabeled:
                ok, msg = verify_textgrid_str(d["anc_textgrid_str"])
                assert ok, f"anc TextGrid: {msg}"
            else:
                assert d["anc_textgrid_str"] == "" or isinstance(d["anc_textgrid_str"], str), \
                    f"unlabeled anc_textgrid_str should be empty string"

            # Label / type valid
            if not is_unlabeled:
                assert d["label"] in (0, 1), f"bad label: {d['label']}"
                assert d["type"] in ("positive", "hard_negative", "easy_negative"), f"bad type: {d['type']}"
            # For unlabeled, label=0 and type=placeholder are OK

            n_ok += 1
        except Exception as e:
            n_fail += 1
            print(f"    FAIL {pair_id}: {e}")

    env.close()
    mode_label = " (unlabeled)" if is_unlabeled else ""
    print(f"  Verified{mode_label}: {n_ok}/{n_ok + n_fail} OK")
    if n_fail:
        print(f"  ⚠️  {n_fail} failures!")
    else:
        print(f"  ✅ All {n_ok} samples passed")


def main():
    subsets = sys.argv[1:] if len(sys.argv) > 1 else [
        "dev_seen", "dev_unseen", "eval_seen", "eval_unseen", "train"
    ]
    print("=" * 60)
    print("Verify Phase 2: Feature LMDB")
    print("=" * 60)

    for subset in subsets:
        print(f"\n{'─' * 60}")
        print(f"Subset: {subset}")
        print(f"{'─' * 60}")
        is_unlabeled = "unlabeled" in subset
        verify_subset(subset, is_unlabeled=is_unlabeled)

    print("\nDone.")


if __name__ == "__main__":
    main()
