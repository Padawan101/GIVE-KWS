"""
Stage 2 prerequisite check: verify that per-frame reliability target has
sufficient dynamic range across SNR levels.

Supports two modes:
  - cosine:  r = clamp(cos(noisy, clean), 0, 1)      [original E4]
  - reldist: r = exp(-d/τ), d = ||n-c||²/(||c||²+ε)  [E4R repair]

Usage:
    # Original cosine check
    python scripts/check_reliability_target.py \
        --train_lmdb_path ./local_data/lmdb/features_train \
        --train_snrs 3,6,9,0,-5,-10 --num_samples 2000

    # E4R: sweep τ to find optimal value
    python scripts/check_reliability_target.py \
        --train_lmdb_path ./local_data/lmdb/features_train \
        --train_snrs 3,6,9,0,-5,-10 --num_samples 2000 \
        --mode reldist --tau_sweep 0.1,0.15,0.2,0.25,0.3,0.4,0.5

Pass criteria (E4R spec §1.1):
  (a) −10dB median ∈ [0.4, 0.6], clean ≈ 1.0, 9dB ≥ 0.85
  (b) Adjacent SNR medians gap > 0.03 (monotonic)
"""

import argparse
import os
import sys
import numpy as np
import lmdb
import msgpack
import msgpack_numpy

msgpack_numpy.patch()

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))


def compute_frame_cosine_sim(noisy, clean):
    """Compute per-frame cosine similarity between noisy and clean features.

    Args:
        noisy: [T, D] numpy array
        clean: [T, D] numpy array

    Returns:
        cosine_sims: [T] numpy array, clipped to [0, 1]
    """
    noisy_norm = noisy / (np.linalg.norm(noisy, axis=-1, keepdims=True) + 1e-8)
    clean_norm = clean / (np.linalg.norm(clean, axis=-1, keepdims=True) + 1e-8)
    cos_sim = (noisy_norm * clean_norm).sum(axis=-1)
    return np.clip(cos_sim, 0.0, 1.0)


def compute_frame_reldist_d(noisy, clean):
    """Compute per-frame relative squared distance (τ-independent).

    d_t = ||noisy_t − clean_t||² / (||clean_t||² + ε)

    Returns:
        d: [T] numpy array (non-negative)
    """
    diff = noisy - clean
    d = (diff * diff).sum(axis=-1) / ((clean * clean).sum(axis=-1) + 1e-8)
    return d


def collect_per_snr_values(env, sampled_keys, snr_list, mode, tau):
    """Read LMDB and compute per-SNR reliability values."""
    results = {'clean': []}
    for snr in snr_list:
        results[f'{snr}dB'] = []

    skipped = 0

    with env.begin() as txn:
        for pair_id in sampled_keys:
            buf = txn.get(pair_id.encode('utf-8'))
            if buf is None:
                skipped += 1
                continue

            fd = msgpack.unpackb(buf, raw=False, strict_map_key=False)

            if 'com_audi_fea' not in fd or fd['com_audi_fea'] is None:
                skipped += 1
                continue

            clean_fea = np.asarray(fd['com_audi_fea']).copy()
            T_clean = clean_fea.shape[0]
            if T_clean == 0:
                skipped += 1
                continue

            # Clean vs clean = perfect reliability
            results['clean'].extend([1.0] * T_clean)

            if 'noisy_com_audi_feas' not in fd:
                continue

            noisy_dict = fd['noisy_com_audi_feas']
            for snr in snr_list:
                snr_key = snr
                if snr_key not in noisy_dict:
                    if str(snr_key) in noisy_dict:
                        snr_key = str(snr_key)
                    else:
                        continue

                noisy_fea = np.asarray(noisy_dict[snr_key]).copy()
                if noisy_fea.shape[0] != T_clean:
                    continue

                if mode == 'cosine':
                    vals = compute_frame_cosine_sim(noisy_fea, clean_fea)
                else:  # reldist
                    d = compute_frame_reldist_d(noisy_fea, clean_fea)
                    vals = np.exp(-d / tau)

                results[f'{snr}dB'].extend(vals.tolist())

    return results, skipped


def collect_raw_distances(env, sampled_keys, snr_list):
    """Read LMDB once and cache raw d_t values (τ-independent).

    Returns:
        d_cache: dict mapping SNR label → list of d_t values
        skipped: int
    """
    d_cache = {'clean': []}
    for snr in snr_list:
        d_cache[f'{snr}dB'] = []

    skipped = 0
    n_clean_frames = 0

    with env.begin() as txn:
        for pair_id in sampled_keys:
            buf = txn.get(pair_id.encode('utf-8'))
            if buf is None:
                skipped += 1
                continue

            fd = msgpack.unpackb(buf, raw=False, strict_map_key=False)

            if 'com_audi_fea' not in fd or fd['com_audi_fea'] is None:
                skipped += 1
                continue

            clean_fea = np.asarray(fd['com_audi_fea']).copy()
            T_clean = clean_fea.shape[0]
            if T_clean == 0:
                skipped += 1
                continue

            n_clean_frames += T_clean
            # Clean d = 0.0 → exp(-0/τ) = 1.0 for any τ
            d_cache['clean'].extend([0.0] * T_clean)

            if 'noisy_com_audi_feas' not in fd:
                continue

            noisy_dict = fd['noisy_com_audi_feas']
            for snr in snr_list:
                snr_key = snr
                if snr_key not in noisy_dict:
                    if str(snr_key) in noisy_dict:
                        snr_key = str(snr_key)
                    else:
                        continue

                noisy_fea = np.asarray(noisy_dict[snr_key]).copy()
                if noisy_fea.shape[0] != T_clean:
                    continue

                d = compute_frame_reldist_d(noisy_fea, clean_fea)
                d_cache[f'{snr}dB'].extend(d.tolist())

    # Convert to numpy arrays for fast exp
    for key in d_cache:
        d_cache[key] = np.array(d_cache[key])

    return d_cache, skipped


def print_table(results, snr_list, label_prefix=""):
    """Print statistics table and return medians dict."""
    print(f"\n{'='*70}")
    print(f"{'SNR':>10} | {'Count':>8} | {'Median':>8} | {'Mean':>8} | {'Std':>8} | {'P10':>8} | {'P90':>8}")
    print(f"{'='*70}")

    medians = {}
    for label in ['clean'] + [f'{snr}dB' for snr in sorted(snr_list, reverse=True)]:
        vals = np.array(results[label])
        if len(vals) == 0:
            print(f"{label:>10} | {'N/A':>8} | --- no data ---")
            continue

        med = np.median(vals)
        medians[label] = med
        print(f"{label:>10} | {len(vals):>8d} | {med:>8.4f} | {np.mean(vals):>8.4f} | "
              f"{np.std(vals):>8.4f} | {np.percentile(vals, 10):>8.4f} | {np.percentile(vals, 90):>8.4f}")

    print(f"{'='*70}")
    return medians


def check_pass_fail(medians, snr_list, mode):
    """Run pass/fail criteria and return whether it passed."""
    print("\n=== Pass/Fail Check ===")
    all_pass = True

    if mode == 'reldist':
        # E4R criteria: −10dB median ∈ [0.4, 0.6], clean ≈ 1.0, 9dB ≥ 0.85
        if '-10dB' in medians:
            m10 = medians['-10dB']
            ok = 0.4 <= m10 <= 0.6
            status = "✅ PASS" if ok else "❌ FAIL"
            print(f"  −10dB median = {m10:.4f} (target: [0.4, 0.6]) {status}")
            if not ok:
                all_pass = False

        if '9dB' in medians:
            m9 = medians['9dB']
            ok = m9 >= 0.85
            status = "✅ PASS" if ok else "❌ FAIL"
            print(f"  9dB median = {m9:.4f} (target: ≥ 0.85) {status}")
            if not ok:
                all_pass = False

    # Monotonicity: check adjacent gaps > 0.03
    check_labels = ['clean'] + [f'{snr}dB' for snr in sorted(snr_list, reverse=True)]
    available = [l for l in check_labels if l in medians]

    if len(available) >= 2:
        monotonic = True
        for i in range(len(available) - 1):
            gap = medians[available[i]] - medians[available[i+1]]
            status = "✅" if gap > 0.03 else "❌"
            print(f"  {available[i]} → {available[i+1]}: gap = {gap:.4f} {status}")
            if gap <= 0.03:
                monotonic = False
        print(f"  Monotonicity: {'✅ PASS' if monotonic else '❌ FAIL'}")
        if not monotonic:
            all_pass = False

    return all_pass


def main():
    parser = argparse.ArgumentParser(description='Stage 2 prerequisite check')
    parser.add_argument('--train_lmdb_path', type=str, required=True,
                        help='Path to the train LMDB directory')
    parser.add_argument('--train_snrs', type=str, default='3,6,9,0,-5,-10',
                        help='Comma-separated SNR values to check')
    parser.add_argument('--num_samples', type=int, default=2000,
                        help='Number of pairs to sample')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--mode', type=str, default='cosine',
                        choices=['cosine', 'reldist'],
                        help='Target metric: cosine (original E4) or reldist (E4R)')
    parser.add_argument('--tau', type=float, default=1.0,
                        help='Temperature for reldist mode (single value)')
    parser.add_argument('--tau_sweep', type=str, default=None,
                        help='Comma-separated τ values to sweep (e.g. 0.1,0.15,0.2,0.25,0.3,0.4,0.5)')
    args = parser.parse_args()

    snr_list = [int(s) for s in args.train_snrs.split(',')]
    rng = np.random.default_rng(args.seed)

    train_lmdb_path = args.train_lmdb_path
    if not os.path.exists(train_lmdb_path):
        print(f"ERROR: LMDB path not found: {train_lmdb_path}")
        sys.exit(1)

    env = lmdb.open(train_lmdb_path, readonly=True, lock=False,
                    readahead=False, max_readers=1, max_spare_txns=1)
    with env.begin() as txn:
        keys_buf = txn.get(b'__keys__')
        if keys_buf is None:
            print("ERROR: No __keys__ found in LMDB")
            sys.exit(1)
        all_keys = msgpack.unpackb(keys_buf, raw=False, strict_map_key=False)

    if len(all_keys) == 0:
        print("ERROR: LMDB is empty")
        sys.exit(1)

    n_samples = min(args.num_samples, len(all_keys))
    sampled_keys = rng.choice(all_keys, size=n_samples, replace=False)
    print(f"Sampled {n_samples} pairs from {len(all_keys)} available")
    print(f"Mode: {args.mode}")

    if args.mode == 'reldist' and args.tau_sweep:
        # === τ sweep mode (cached d_t, single LMDB read) ===
        tau_values = [float(t) for t in args.tau_sweep.split(',')]
        print(f"Sweeping τ = {tau_values}")

        # Read LMDB once, cache raw d_t values
        print("Reading LMDB and caching d_t values...")
        d_cache, skipped = collect_raw_distances(env, sampled_keys, snr_list)
        print(f"Cached d_t for {sum(len(v) for v in d_cache.values()):,} frames (skipped {skipped} pairs)\n")

        # Compact summary table
        sweep_labels = ['clean'] + [f'{snr}dB' for snr in sorted(snr_list, reverse=True)]
        print(f"{'τ':>6} | ", end="")
        for label in sweep_labels:
            print(f"{label:>8}", end=" | ")
        print("Pass?")
        print("-" * (10 + 11 * len(sweep_labels) + 6))

        best_tau = None
        best_score = -1

        for tau in tau_values:
            # Apply exp(-d/τ) to cached distances (no I/O)
            medians = {}
            for label in sweep_labels:
                d_vals = d_cache[label]
                if len(d_vals) > 0:
                    r_vals = np.exp(-d_vals / tau)
                    medians[label] = np.median(r_vals)
                else:
                    medians[label] = float('nan')

            print(f"{tau:>6.3f} | ", end="")
            for label in sweep_labels:
                print(f"{medians[label]:>8.4f}", end=" | ")

            # Quick pass check
            m10 = medians.get('-10dB', float('nan'))
            m9 = medians.get('9dB', float('nan'))
            passed = (0.4 <= m10 <= 0.6) and (m9 >= 0.85)

            # Score: how centered is -10dB around 0.5
            if passed:
                score = 1.0 - abs(m10 - 0.5)
                if score > best_score:
                    best_score = score
                    best_tau = tau

            print("✅" if passed else "❌")

        print()
        if best_tau is not None:
            print(f"★ Best τ = {best_tau} (−10dB median closest to 0.5)")
            print(f"\nFull statistics for τ = {best_tau}:")
            # Reconstruct results dict from cached d_t
            results = {}
            for label in sweep_labels:
                d_vals = d_cache[label]
                results[label] = np.exp(-d_vals / best_tau).tolist() if len(d_vals) > 0 else []
            medians = print_table(results, snr_list)
            check_pass_fail(medians, snr_list, 'reldist')
        else:
            print("❌ No τ value passed all criteria. Consider trying different τ range.")
            # Print raw d_t medians to help diagnose
            print("\nRaw d_t medians (for τ estimation: τ ≈ d_median / ln(2) to get r=0.5):")
            for label in sweep_labels:
                d_vals = d_cache[label]
                if len(d_vals) > 0:
                    d_med = np.median(d_vals)
                    suggested_tau = d_med / np.log(2) if d_med > 0 else float('inf')
                    print(f"  {label:>8}: d_median = {d_med:.4f} → suggested τ ≈ {suggested_tau:.3f}")

    else:
        # === Single mode (cosine or reldist with fixed τ) ===
        tau = args.tau if args.mode == 'reldist' else 1.0
        if args.mode == 'reldist':
            print(f"τ = {tau}")

        results, skipped = collect_per_snr_values(env, sampled_keys, snr_list, args.mode, tau)
        print(f"\nSkipped {skipped} pairs (missing keys or T=0)")
        medians = print_table(results, snr_list)
        check_pass_fail(medians, snr_list, args.mode)

    env.close()
    print("\nDone.")


if __name__ == '__main__':
    main()
