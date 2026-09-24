#!/usr/bin/env python3
"""
Effective SNR Gain Analysis (ICASSP 2027).

Measures how many dB of SNR improvement the stronger system G effectively
provides over the weaker system B at −10 dB.

Reuses EER / data-loading functions from run_significance_test.py to ensure
exact numerical agreement with Table 1.

Usage:
  # smoke test (fast, no CI)
  python3 effective_snr_gain.py --n_boot 0 \\
      --scores_give_avh  results/E1a_convex_base/test_ep2/E1a_convex_base_epoch2_scores.csv \\
      --scores_xeq_avh   results/E0_original_base/test_ep2/E0_original_base_epoch2_scores.csv \\
      --scores_xeq_cnn   results/E0_prior_fixed/test_ep2/E0_prior_fixed_epoch2_scores.csv

  # full run with bootstrap CIs
  python3 effective_snr_gain.py --n_boot 2000 \\
      --scores_give_avh  results/E1a_convex_base/test_ep2/E1a_convex_base_epoch2_scores.csv \\
      --scores_xeq_avh   results/E0_original_base/test_ep2/E0_original_base_epoch2_scores.csv \\
      --scores_xeq_cnn   results/E0_prior_fixed/test_ep2/E0_prior_fixed_epoch2_scores.csv
"""

import os
import sys
import argparse
import time

# Single-threaded BLAS (same rationale as run_significance_test.py)
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

# --- Import shared functions from run_significance_test.py ---
_script_dir = os.path.dirname(os.path.abspath(__file__))
if _script_dir not in sys.path:
    sys.path.insert(0, _script_dir)

from run_significance_test import compute_eer, load_scores, filter_subset, build_matrix  # noqa: E402

# ── Constants ────────────────────────────────────────────────────────────────

ALL_SNRS = ['clean', '5', '0', '-5', '-10']           # all five for build_matrix
NUM_SNRS = ['-10', '-5', '0', '5']                     # numeric, ascending by dB
NUM_SNR_VALS = np.array([-10.0, -5.0, 0.0, 5.0])      # matching NUM_SNRS
MAX_GAIN = 15.0  # dB: 5 − (−10)

# Verification table (Table 1, EER as fractions). Any mismatch → abort.
# Key: (system_label, subset, snr) → expected EER
EXPECTED = {
    # GIVE-KWS (AV-HuBERT) = E1a_convex_base
    ('GIVE-KWS(AVH)', 'inset',  'clean'): 0.0792,
    ('GIVE-KWS(AVH)', 'inset',  'avg'):   0.1075,
    ('GIVE-KWS(AVH)', 'inset',  '-10'):   0.1396,
    ('GIVE-KWS(AVH)', 'outset', 'clean'): 0.0491,
    ('GIVE-KWS(AVH)', 'outset', 'avg'):   0.0687,
    ('GIVE-KWS(AVH)', 'outset', '-10'):   0.0901,
    # XEQ-Matcher (AV-HuBERT) = E0_original_base
    ('XEQ(AVH)',      'inset',  'clean'): 0.1009,
    ('XEQ(AVH)',      'inset',  'avg'):   0.1407,
    ('XEQ(AVH)',      'inset',  '-10'):   0.1867,
    ('XEQ(AVH)',      'outset', 'clean'): 0.0525,
    ('XEQ(AVH)',      'outset', 'avg'):   0.0743,
    ('XEQ(AVH)',      'outset', '-10'):   0.1014,
    # XEQ-Matcher (CNN) = E0_prior_fixed
    ('XEQ(CNN)',      'inset',  'clean'): 0.1337,
    ('XEQ(CNN)',      'inset',  'avg'):   0.2239,
    ('XEQ(CNN)',      'inset',  '-10'):   0.3352,
    ('XEQ(CNN)',      'outset', 'clean'): 0.0737,
    ('XEQ(CNN)',      'outset', 'avg'):   0.1846,
    ('XEQ(CNN)',      'outset', '-10'):   0.3319,
    # Text + audio only = B4_audio_only
    ('AudioOnly',     'inset',  'clean'): 0.1320,
    ('AudioOnly',     'inset',  'avg'):   0.2243,
    ('AudioOnly',     'inset',  '-10'):   0.3353,
    ('AudioOnly',     'outset', 'clean'): 0.0792,
    ('AudioOnly',     'outset', 'avg'):   0.1971,
    ('AudioOnly',     'outset', '-10'):   0.3515,
}
VERIFY_TOL = 5e-4


# ── Interpolation ────────────────────────────────────────────────────────────

def interp_snr_gain(eer_b_vec, e_g, s0=-10.0):
    """Compute effective SNR gain by linear interpolation.

    Args:
        eer_b_vec: length-4 array of B's EER at [-10, -5, 0, 5] dB (ascending).
        e_g:       G's EER at s0.
        s0:        target SNR for G (default -10 dB).

    Returns:
        (delta_snr, status, warn)
          delta_snr: effective SNR gain in dB (float or None)
          status:    'exact' | '>=15' | 'no_gain'
          warn:      non-empty string if B's curve is non-monotonic
    """
    snrs = NUM_SNR_VALS  # [-10, -5, 0, 5]
    eers = np.asarray(eer_b_vec, dtype=np.float64)
    assert len(eers) == 4

    # Check monotonicity: EER should decrease as SNR increases
    warn = ""
    for i in range(len(eers) - 1):
        if eers[i + 1] > eers[i]:
            warn = (f"⚠ Non-monotonic: EER_B({snrs[i]:.0f}dB)="
                    f"{eers[i]*100:.2f}% < EER_B({snrs[i+1]:.0f}dB)="
                    f"{eers[i+1]*100:.2f}%")
            break

    # Case 3: no gain — G is not even better than B at -10 dB
    if e_g > eers[0]:
        return None, 'no_gain', warn

    # Scan from -10 upward, find first bracket where e_g falls
    for i in range(len(eers) - 1):
        if eers[i] >= e_g >= eers[i + 1]:
            # Linear interpolation
            denom = eers[i] - eers[i + 1]
            if denom == 0:
                s_star = snrs[i]
            else:
                s_star = snrs[i] + (eers[i] - e_g) / denom * (snrs[i + 1] - snrs[i])
            delta = s_star - s0
            return delta, 'exact', warn

    # e_g < EER_B(5 dB) — exceeds our measurement range
    return MAX_GAIN, '>=15', warn


# ── EER helpers for matrices ─────────────────────────────────────────────────

def _eer_at_snr_col(lab, M, col_idx, row_idx):
    """EER for one SNR column on resampled rows."""
    return compute_eer(lab[row_idx], M[row_idx, col_idx])


def _avg_eer(lab, M, row_idx):
    """Mean over all SNR columns (matches Table 1 'avg')."""
    return float(np.mean([compute_eer(lab[row_idx], M[row_idx, j])
                          for j in range(M.shape[1])]))


def _eer_for_snr(lab, M, snr_list, target_snr, row_idx):
    """EER at a specific SNR given the snr_list ordering."""
    j = snr_list.index(target_snr)
    return compute_eer(lab[row_idx], M[row_idx, j])


def _eer_vec_numeric(lab, M, snr_list, row_idx):
    """Return EER at [-10, -5, 0, 5] dB in ascending order."""
    return np.array([_eer_for_snr(lab, M, snr_list, s, row_idx)
                     for s in NUM_SNRS])


# ── Verification ─────────────────────────────────────────────────────────────

def verify_system(label, lab, M, snr_list, subset_name):
    """Check clean / avg / -10 against Table 1. Returns list of failures."""
    full = np.arange(len(lab))
    fails = []

    for snr_key in ('clean', 'avg', '-10'):
        key = (label, subset_name, snr_key)
        if key not in EXPECTED:
            continue
        expected = EXPECTED[key]
        if snr_key == 'avg':
            actual = _avg_eer(lab, M, full)
        else:
            actual = _eer_for_snr(lab, M, snr_list, snr_key, full)
        if abs(actual - expected) > VERIFY_TOL:
            fails.append(f"  {key}: expected {expected*100:.2f}%, "
                         f"got {actual*100:.2f}%")
    return fails


# ── Bootstrap ────────────────────────────────────────────────────────────────

def bootstrap_snr_gain(lab, G_mat, B_mat, snr_list,
                       n_boot=2000, seed=42):
    """Pair-level cluster bootstrap for effective SNR gain.

    Resamples pairs (whole rows across all 5 SNRs), recomputes G's EER at
    −10 dB and B's 4-point numeric EER curve, then interpolates.

    Boundary handling (symmetric with the upper bound):
      - ≥15 resamples: assigned MAX_GAIN; if frac >2.5%, CI upper → "≥15"
      - no_gain resamples: assigned −MAX_GAIN (sentinel); if frac >2.5%,
        CI lower → "≤0"  (truthfully: CI includes zero or negative gain)

    Returns dict with keys:
        point_delta, point_status, point_warn,
        e_g, eer_b_vec (4-element),
        ci_lo, ci_hi, frac_ge15, frac_no_gain
    """
    TARGET_SNR = '-10'
    S0 = -10.0
    P = len(lab)
    full = np.arange(P)

    # Point estimate
    e_g = _eer_for_snr(lab, G_mat, snr_list, TARGET_SNR, full)
    eer_b_vec = _eer_vec_numeric(lab, B_mat, snr_list, full)
    delta, status, warn = interp_snr_gain(eer_b_vec, e_g, S0)

    result = dict(
        e_g=e_g, eer_b_vec=eer_b_vec,
        point_delta=delta, point_status=status, point_warn=warn,
        ci_lo=None, ci_hi=None, frac_ge15=None, frac_no_gain=None,
    )

    if n_boot <= 0 or status == 'no_gain':
        return result

    rng = np.random.default_rng(seed)
    deltas = np.empty(n_boot)
    n_ge15 = 0
    n_no_gain = 0
    t0 = time.time()
    step = max(1, n_boot // 10)

    for i in range(n_boot):
        idx = rng.integers(0, P, P)
        eg_i = _eer_for_snr(lab, G_mat, snr_list, TARGET_SNR, idx)
        eb_i = _eer_vec_numeric(lab, B_mat, snr_list, idx)
        d_i, st_i, _ = interp_snr_gain(eb_i, eg_i, S0)

        if st_i == '>=15':
            deltas[i] = MAX_GAIN
            n_ge15 += 1
        elif st_i == 'no_gain':
            # Sentinel: symmetric with MAX_GAIN on the upper side.
            # Using −MAX_GAIN ensures no_gain resamples pull the lower
            # percentile down rather than silently clamping it at zero.
            deltas[i] = -MAX_GAIN
            n_no_gain += 1
        else:
            deltas[i] = d_i

        if (i + 1) % step == 0:
            el = time.time() - t0
            eta = el / (i + 1) * (n_boot - i - 1)
            print(f"    bootstrap: {i+1}/{n_boot}  "
                  f"({el:.0f}s, eta {eta:.0f}s)", flush=True)

    frac_ge15 = n_ge15 / n_boot
    frac_no_gain = n_no_gain / n_boot

    ci_lo_raw = float(np.percentile(deltas, 2.5))
    ci_hi_raw = float(np.percentile(deltas, 97.5))

    # Upper bound: if >2.5% of resamples hit the ceiling, truncate
    if frac_ge15 > 0.025 or status == '>=15':
        ci_hi = None  # reported as "≥15"
    else:
        ci_hi = ci_hi_raw

    # Lower bound: if >2.5% of resamples are no_gain, truncate
    if frac_no_gain > 0.025:
        ci_lo = None  # reported as "≤0"
    else:
        ci_lo = ci_lo_raw

    result.update(ci_lo=ci_lo, ci_hi=ci_hi,
                  frac_ge15=frac_ge15, frac_no_gain=frac_no_gain)
    return result


# ── Per-SNR EER table (§4.1) ─────────────────────────────────────────────────

def print_full_eer_table(systems, subset_name):
    """Print EER at all 5 SNRs for each system. systems is list of
    (label, lab, M, snr_list) tuples."""
    # Header
    header = f"{'System':<25s}"
    for s in ALL_SNRS:
        header += f"  {s:>7s}"
    header += f"  {'avg':>7s}"
    print(header)
    print("-" * len(header))

    lines = [header, "-" * len(header)]

    for label, lab, M, snr_list in systems:
        full = np.arange(len(lab))
        row = f"{label:<25s}"
        eers = []
        for s in ALL_SNRS:
            e = _eer_for_snr(lab, M, snr_list, s, full)
            eers.append(e)
            row += f"  {e*100:7.2f}"
        row += f"  {np.mean(eers)*100:7.2f}"
        print(row)
        lines.append(row)

    print()
    return lines


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description="Effective SNR Gain Analysis (ICASSP 2027)")
    ap.add_argument('--scores_give_avh', required=True,
                    help='GIVE-KWS, AV-HuBERT score CSV')
    ap.add_argument('--scores_xeq_avh', required=True,
                    help='XEQ-Matcher, AV-HuBERT score CSV')
    ap.add_argument('--scores_xeq_cnn', required=True,
                    help='XEQ-Matcher, CNN-ResNet score CSV')
    ap.add_argument('--scores_audio_only', default='',
                    help='Text + audio only score CSV (optional; skip #3/#4 if absent)')
    ap.add_argument('--n_boot', type=int, default=2000,
                    help='Bootstrap iterations (0 = skip CI)')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--out_dir', default='./results/effective_snr_gain')
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    # ── Load score files ─────────────────────────────────────────────────
    print("Loading score files ...", flush=True)
    df_give_avh = load_scores(args.scores_give_avh)
    df_xeq_avh  = load_scores(args.scores_xeq_avh)
    df_xeq_cnn  = load_scores(args.scores_xeq_cnn)

    has_audio_only = (args.scores_audio_only
                      and os.path.isfile(args.scores_audio_only))
    if has_audio_only:
        df_audio_only = load_scores(args.scores_audio_only)
        print(f"  Audio-only scores loaded: {args.scores_audio_only}")
    else:
        df_audio_only = None
        print("  No audio-only scores; comparisons #3 and #4 will be skipped.")

    # ── Define comparisons ───────────────────────────────────────────────
    # Each: (id, label, df_G, sys_G_label, df_B, sys_B_label)
    comparisons = [
        (1, "GIVE(AVH) vs XEQ(AVH)",  df_give_avh, 'GIVE-KWS(AVH)',
         df_xeq_avh, 'XEQ(AVH)'),
        (2, "GIVE(AVH) vs XEQ(CNN)",   df_give_avh, 'GIVE-KWS(AVH)',
         df_xeq_cnn, 'XEQ(CNN)'),
    ]
    if has_audio_only:
        comparisons += [
            (3, "GIVE(AVH) vs AudioOnly", df_give_avh, 'GIVE-KWS(AVH)',
             df_audio_only, 'AudioOnly'),
            (4, "XEQ(CNN) vs AudioOnly",  df_xeq_cnn, 'XEQ(CNN)',
             df_audio_only, 'AudioOnly'),
        ]

    subsets = ['inset', 'outset']
    subset_labels = {'inset': 'Eval-seen', 'outset': 'Eval-blind'}

    # ── Verification ─────────────────────────────────────────────────────
    print("\n" + "=" * 80)
    print("VERIFICATION: checking EER against Table 1 (tol = ±%.4f)" % VERIFY_TOL)
    print("=" * 80)

    all_verify_fails = []
    # We need to build matrices for each (system, subset) used in comparisons.
    # Cache them: key = (df_id, subset) → (lab, M, snr_list)
    _matrix_cache = {}

    def get_matrix(df, subset):
        """Build a single-system matrix (against itself, just for EER)."""
        k = (id(df), subset)
        if k in _matrix_cache:
            return _matrix_cache[k]
        sub_df = filter_subset(df, subset)
        # build_matrix needs two systems; use same system twice
        lab, A, _, dropped = build_matrix(sub_df, sub_df, ALL_SNRS)
        _matrix_cache[k] = (lab, A, ALL_SNRS)
        return lab, A, ALL_SNRS

    # Verify each system used
    systems_to_verify = [
        ('GIVE-KWS(AVH)', df_give_avh),
        ('XEQ(AVH)',       df_xeq_avh),
        ('XEQ(CNN)',       df_xeq_cnn),
    ]
    if has_audio_only:
        systems_to_verify.append(('AudioOnly', df_audio_only))

    for sys_label, df in systems_to_verify:
        for sub in subsets:
            lab, M, snr_list = get_matrix(df, sub)
            fails = verify_system(sys_label, lab, M, snr_list, sub)
            if fails:
                print(f"\n  ✗ {sys_label} / {subset_labels[sub]}:")
                for f in fails:
                    print(f)
                all_verify_fails.extend(fails)
            else:
                print(f"  ✓ {sys_label} / {subset_labels[sub]}")

    if all_verify_fails:
        print("\n" + "!" * 80)
        print("VERIFICATION FAILED. Aborting — do NOT use results.")
        print("!" * 80)
        sys.exit(1)
    print("\nAll verifications passed.\n")

    # ── §4.1: Full EER table at all 5 SNRs ──────────────────────────────
    print("=" * 80)
    print("Per-SNR EER Table (new data: 5/0/-5 dB not in Table 1)")
    print("=" * 80)

    full_eer_lines = {}
    for sub in subsets:
        print(f"\n### {subset_labels[sub]}\n")
        sys_data = []
        for sys_label, df in systems_to_verify:
            lab, M, snr_list = get_matrix(df, sub)
            sys_data.append((sys_label, lab, M, snr_list))
        full_eer_lines[sub] = print_full_eer_table(sys_data, sub)

    # ── Gain analysis ────────────────────────────────────────────────────
    print("=" * 80)
    print("Effective SNR Gain (target = −10 dB)")
    print("=" * 80 + "\n")

    gain_rows = []

    for comp_id, comp_label, df_g, g_label, df_b, b_label in comparisons:
        for sub in subsets:
            tag = f"#{comp_id} {comp_label} / {subset_labels[sub]}"
            print(f"[{tag}]", flush=True)

            sub_g = filter_subset(df_g, sub)
            sub_b = filter_subset(df_b, sub)

            try:
                lab, G_mat, B_mat, dropped = build_matrix(
                    sub_g, sub_b, ALL_SNRS)
            except ValueError as e:
                print(f"  ERROR: {e}")
                gain_rows.append(dict(
                    comp_id=comp_id, comp_label=comp_label,
                    subset=subset_labels[sub], error=str(e)))
                continue

            assert dropped == 0, (
                f"dropped={dropped} pairs in gain analysis for {tag}; "
                f"pair set differs from verification. Aborting.")
            print(f"  pairs={len(lab)}, dropped={dropped}", flush=True)

            r = bootstrap_snr_gain(
                lab, G_mat, B_mat, ALL_SNRS,
                n_boot=args.n_boot, seed=args.seed)

            # Format output
            e_g_pct = f"{r['e_g']*100:.2f}%"

            if r['point_status'] == 'exact':
                delta_str = f"{r['point_delta']:.1f} dB"
                s_star_str = f"{-10.0 + r['point_delta']:.1f} dB"
            elif r['point_status'] == '>=15':
                delta_str = "≥ 15 dB"
                s_star_str = "> 5 dB"
            else:
                delta_str = "—  (G not better)"
                s_star_str = "—"

            if r['point_status'] != 'no_gain' and (
                    r['ci_lo'] is not None or r['ci_hi'] is not None):
                ci_lo_s = (f"{r['ci_lo']:.1f}" if r['ci_lo'] is not None
                           else "≤0")
                ci_hi_s = (f"{r['ci_hi']:.1f}" if r['ci_hi'] is not None
                           else "≥15")
                ci_str = f"[{ci_lo_s}, {ci_hi_s}]"
            else:
                ci_str = "—"

            frac_ge15_str = (f"{r['frac_ge15']*100:.1f}%"
                             if r['frac_ge15'] is not None else "—")
            frac_ng_str = (f"{r['frac_no_gain']*100:.1f}%"
                           if r['frac_no_gain'] is not None else "—")

            warn_str = r['point_warn'] if r['point_warn'] else ""

            print(f"  e_G = {e_g_pct}  |  Δ_SNR = {delta_str}  |  "
                  f"s* = {s_star_str}  |  95% CI = {ci_str}  |  "
                  f"≥15 frac = {frac_ge15_str}  |  "
                  f"no_gain frac = {frac_ng_str}")
            if warn_str:
                print(f"  {warn_str}")
            print()

            gain_rows.append(dict(
                comp_id=comp_id, comp_label=comp_label,
                subset=subset_labels[sub],
                e_g=e_g_pct, s_star=s_star_str,
                delta=delta_str, ci=ci_str,
                frac_ge15=frac_ge15_str, frac_no_gain=frac_ng_str,
                status=r['point_status'],
                warn=warn_str, error=None,
            ))

    # ── Write report ─────────────────────────────────────────────────────
    rpt_path = os.path.join(args.out_dir, "Effective_SNR_Gain_Report.md")
    with open(rpt_path, "w", encoding="utf-8") as f:
        f.write("# Effective SNR Gain Report\n\n")
        f.write("- Target SNR: **−10 dB**\n")
        f.write(f"- Bootstrap: N = {args.n_boot}, seed = {args.seed}\n")
        f.write(f"- Verification tolerance: ±{VERIFY_TOL}\n\n")

        # §4.1 Per-SNR EER table
        f.write("## Per-SNR EER Table\n\n")
        for sub in subsets:
            f.write(f"### {subset_labels[sub]}\n\n```\n")
            for line in full_eer_lines[sub]:
                f.write(line + "\n")
            f.write("```\n\n")

        # §4.2 Gain table
        f.write("## Effective SNR Gain\n\n")
        f.write("| # | Comparison | Subset | e_G | s* | Δ_SNR | "
                "95% CI | ≥15 frac | no_gain frac | Status |\n")
        f.write("|---|---|---|---:|---:|---:|---|---:|---:|---|\n")
        for r in gain_rows:
            if r.get('error'):
                f.write(f"| {r['comp_id']} | {r['comp_label']} | "
                        f"{r['subset']} | ERROR | | | | | | |\n")
                continue
            f.write(f"| {r['comp_id']} | {r['comp_label']} | "
                    f"{r['subset']} | {r['e_g']} | {r['s_star']} | "
                    f"{r['delta']} | {r['ci']} | {r['frac_ge15']} | "
                    f"{r['frac_no_gain']} | {r['status']} |\n")
            if r['warn']:
                f.write(f"| | ⚠ {r['warn']} | | | | | | | | |\n")

        f.write("\n## Interpretation Guide\n\n")
        f.write("- **exact**: B reaches G's EER within measured SNR range; "
                "gain is precisely quantified\n")
        f.write("- **≥ 15 dB**: B cannot reach G's EER at any tested SNR; "
                "gain exceeds measurement range\n")
        f.write("- **no_gain**: G is not better than B at the target SNR\n")

    print(f"\nReport → {rpt_path}")


# ── Self-test (§3.7) ─────────────────────────────────────────────────────────

def _self_test():
    """Run the four interpolation unit tests from the spec."""
    print("Running interpolation self-tests ...\n")
    ok = True

    # Test 1: exact
    eer_b = [0.20, 0.15, 0.10, 0.05]  # at -10, -5, 0, 5 dB
    d, st, w = interp_snr_gain(eer_b, 0.125, -10.0)
    expected_s_star = -2.5
    expected_delta = 7.5
    if abs(d - expected_delta) > 1e-6 or st != 'exact':
        print(f"  FAIL test 1: got delta={d}, status={st}, "
              f"expected {expected_delta}")
        ok = False
    else:
        print(f"  PASS test 1: delta={d:.1f} dB (expected {expected_delta})")

    # Test 2: exceeds upper bound
    d, st, w = interp_snr_gain(eer_b, 0.03, -10.0)
    if st != '>=15':
        print(f"  FAIL test 2: got status={st}, expected '>=15'")
        ok = False
    else:
        print(f"  PASS test 2: status='{st}' (expected '>=15')")

    # Test 3: no gain
    d, st, w = interp_snr_gain(eer_b, 0.25, -10.0)
    if st != 'no_gain':
        print(f"  FAIL test 3: got status={st}, expected 'no_gain'")
        ok = False
    else:
        print(f"  PASS test 3: status='{st}' (expected 'no_gain')")

    # Test 4: non-monotonic — e_G=15.5% falls between -10 (20%) and -5 (15%)
    # s* = -10 + (20-15.5)/(20-15) * (-5-(-10)) = -10 + 4.5/5 * 5 = -5.5
    # delta = -5.5 - (-10) = 4.5 dB
    eer_b_nm = [0.20, 0.15, 0.16, 0.05]
    d, st, w = interp_snr_gain(eer_b_nm, 0.155, -10.0)
    expected_delta_4 = 4.5
    if not w:
        print(f"  FAIL test 4: expected warning, got none")
        ok = False
    elif abs(d - expected_delta_4) > 1e-6:
        print(f"  FAIL test 4: expected delta={expected_delta_4}, got {d}")
        ok = False
    else:
        print(f"  PASS test 4: delta={d:.1f} dB (expected {expected_delta_4}), "
              f"warning='{w}'")

    print()
    if ok:
        print("All self-tests passed ✓\n")
    else:
        print("Some self-tests FAILED ✗\n")
        sys.exit(1)


if __name__ == '__main__':
    if '--self-test' in sys.argv:
        _self_test()
    else:
        main()
