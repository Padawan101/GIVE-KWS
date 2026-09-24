#!/usr/bin/env python3
"""
Significance testing for the ICASSP 2027 paper (paired cluster bootstrap).

Design
  Group 1 (6 cells): GIVE-KWS vs XEQ-Matcher under AV-HuBERT.
                     Claim = significant. Bonferroni alpha = 0.05 / 6.
  Group 2 (2 cells): GIVE-KWS vs XEQ-Matcher under CNN-ResNet at -10 dB.
                     Claim = no effect. Uncorrected alpha = 0.05 (95% CI),
                     so the null claim is not made easier by correction.

Resampling
  Pairs are the resampling unit. Each pair_id appears once per SNR, so the
  data are arranged as a (n_pairs x n_snr) matrix and whole rows are
  resampled -- a pair's five SNR versions stay together. 'avg' is the mean
  of per-condition EERs (matching Table 1), not a pooled EER.

Implementation note
  The bootstrap loop uses numpy only. Repeated pandas groupby/iloc inside a
  10k-iteration loop is what caused the earlier segmentation fault.

Usage
  # quick smoke test first (seconds): confirms verification passes
  python3 run_significance_test.py --n_boot 200 ...
  # full run
  python3 run_significance_test.py ...
"""

import os

# Single-threaded BLAS: the bootstrap is single-threaded anyway, and pinning
# threads avoids a known class of OpenMP/OpenBLAS segfaults. Must precede
# the numpy import.
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

SNRS = ['clean', '5', '0', '-5', '-10']

# Table 1 values (EER, fraction) used to verify the pipeline. Any mismatch
# means the score files, subset filter or SNR strings are wrong.
EXPECTED = {
    # (group, subset, snr): (EER_GIVE, EER_XEQ)
    (1, 'inset',  'clean'): (0.0792, 0.1009),
    (1, 'inset',  'avg'):   (0.1075, 0.1407),
    (1, 'inset',  '-10'):   (0.1396, 0.1867),
    (1, 'outset', 'clean'): (0.0491, 0.0525),
    (1, 'outset', 'avg'):   (0.0687, 0.0743),
    (1, 'outset', '-10'):   (0.0901, 0.1014),
    (2, 'inset',  '-10'):   (0.3318, 0.3352),
    (2, 'outset', '-10'):   (0.3313, 0.3319),
}
VERIFY_TOL = 5e-4   # Table 1 values are rounded to 4 decimals


def compute_eer(label, pred):
    """Identical to error_analysis.py / test.py so numbers match Table 1."""
    fpr, tpr, _ = roc_curve(label, pred)
    fnr = 1.0 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    return float((fpr[i] + fnr[i]) / 2.0)


def load_scores(path):
    df = pd.read_csv(path)
    need = {'pair_id', 'label', 'snr', 'subset', 'score'}
    missing = need - set(df.columns)
    if missing:
        sys.exit(f"[ERROR] {path}: missing columns {sorted(missing)}; "
                 f"found {list(df.columns)}")
    df = df[['pair_id', 'label', 'snr', 'subset', 'score']].copy()
    df['pair_id'] = df['pair_id'].astype(str)
    df['snr'] = (df['snr'].astype(str).str.replace('dB', '', regex=False)
                 .str.strip().str.lower())
    df['subset'] = df['subset'].astype(str).str.strip().str.lower()
    return df


def filter_subset(df, which):
    s = df['subset']
    if which == 'inset':
        m = s.str.contains('inset') | (s.str.contains('seen')
                                       & ~s.str.contains('unseen'))
    else:
        m = s.str.contains('outset') | s.str.contains('unseen')
    return df[m]


def build_matrix(df_a, df_b, snr_list):
    """Align two systems into labels (P,), A (P,S), B (P,S) by pair_id."""
    avail = sorted(set(df_a['snr']) & set(df_b['snr']))
    absent = [s for s in snr_list if s not in avail]
    if absent:
        raise ValueError(f"SNR {absent} not found (available: {avail}). "
                         f"Check SNR strings in the score files.")

    a = df_a[df_a['snr'].isin(snr_list)]
    b = df_b[df_b['snr'].isin(snr_list)]
    m = a.merge(b, on=['pair_id', 'snr'], suffixes=('_a', '_b'))
    if len(m) == 0:
        raise ValueError("merge produced 0 rows (pair_id mismatch?)")
    if not np.array_equal(m['label_a'].values, m['label_b'].values):
        raise ValueError("label differs between systems for the same pair")

    try:
        sa = m.pivot(index='pair_id', columns='snr', values='score_a')
        sb = m.pivot(index='pair_id', columns='snr', values='score_b')
        lb = m.pivot(index='pair_id', columns='snr', values='label_a')
    except ValueError as e:
        raise ValueError(f"duplicate (pair_id, snr) rows: {e}")

    sa, sb, lb = sa[snr_list], sb[snr_list], lb[snr_list]
    keep = sa.notna().all(1) & sb.notna().all(1) & lb.notna().all(1)
    dropped = int((~keep).sum())
    lab = lb[keep].values
    if not (lab == lab[:, [0]]).all():
        raise ValueError("a pair's label differs across SNRs")
    return (lab[:, 0].astype(int),
            sa[keep].values.astype(np.float64),
            sb[keep].values.astype(np.float64),
            dropped)


def mean_eer(lab, M, idx):
    """Mean over SNR columns of per-column EER, on resampled rows idx."""
    l = lab[idx]
    return float(np.mean([compute_eer(l, M[idx, j])
                          for j in range(M.shape[1])]))


def bootstrap(lab, A, B, n_boot, alpha, seed, tag):
    P = len(lab)
    full = np.arange(P)
    ea0, eb0 = mean_eer(lab, A, full), mean_eer(lab, B, full)

    rng = np.random.default_rng(seed)
    deltas = np.empty(n_boot)
    t0 = time.time()
    step = max(1, n_boot // 10)
    for i in range(n_boot):
        idx = rng.integers(0, P, P)
        deltas[i] = mean_eer(lab, A, idx) - mean_eer(lab, B, idx)
        if (i + 1) % step == 0:
            el = time.time() - t0
            print(f"    {tag}: {i+1}/{n_boot}  "
                  f"({el:.0f}s, eta {el/(i+1)*(n_boot-i-1):.0f}s)",
                  flush=True)

    lo, hi = np.percentile(deltas, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    tail = min(np.mean(deltas <= 0), np.mean(deltas >= 0))
    if tail == 0:
        p, p_str = 2.0 / n_boot, f"< {2.0 / n_boot:.4f}"
    else:
        p, p_str = 2.0 * tail, f"{2.0 * tail:.4f}"
    return dict(eer_a=ea0, eer_b=eb0, delta=ea0 - eb0,
                lo=lo, hi=hi, p=p, p_str=p_str)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scores_e1a', required=True,
                    help='GIVE-KWS, AV-HuBERT')
    ap.add_argument('--scores_e0_base', required=True,
                    help='XEQ-Matcher, AV-HuBERT')
    ap.add_argument('--scores_e5_cnn', required=True,
                    help='GIVE-KWS, CNN-ResNet')
    ap.add_argument('--scores_e0_prior', required=True,
                    help='XEQ-Matcher, CNN-ResNet')
    ap.add_argument('--n_boot', type=int, default=10000)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--out_dir', default='./results/significance_test_results')
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    # Resolving a Bonferroni tail needs enough resamples beyond it.
    min_tail = args.n_boot * (0.05 / 6.0) / 2.0
    if min_tail < 20:
        print(f"[WARN] n_boot={args.n_boot} leaves ~{min_tail:.1f} resamples "
              f"in the Group-1 tail; CIs are unreliable. Use >= 5000 for "
              f"the reported run (this is fine for a smoke test).\n")

    print("Loading score files ...", flush=True)
    d = {k: load_scores(getattr(args, k)) for k in
         ('scores_e1a', 'scores_e0_base', 'scores_e5_cnn', 'scores_e0_prior')}

    g1_alpha, g2_alpha = 0.05 / 6.0, 0.05
    cells = [
        (1, 'inset', 'clean'), (1, 'inset', 'avg'), (1, 'inset', '-10'),
        (1, 'outset', 'clean'), (1, 'outset', 'avg'), (1, 'outset', '-10'),
        (2, 'inset', '-10'), (2, 'outset', '-10'),
    ]
    pair_of = {1: ('scores_e1a', 'scores_e0_base'),
               2: ('scores_e5_cnn', 'scores_e0_prior')}

    rows, verify_fail = [], []
    for grp, sub, snr in cells:
        ka, kb = pair_of[grp]
        alpha = g1_alpha if grp == 1 else g2_alpha
        snr_list = SNRS if snr == 'avg' else [snr]
        tag = f"G{grp} {sub:6s} {snr:5s}"
        print(f"\n[{tag}]", flush=True)
        try:
            lab, A, B, dropped = build_matrix(
                filter_subset(d[ka], sub), filter_subset(d[kb], sub), snr_list)
        except ValueError as e:
            print(f"  [ERROR] {e}")
            rows.append((grp, sub, snr, None, alpha))
            verify_fail.append(tag)
            continue
        print(f"  pairs={len(lab)}  snr_cols={A.shape[1]}  "
              f"pos={int(lab.sum())}  dropped={dropped}", flush=True)

        r = bootstrap(lab, A, B, args.n_boot, alpha, args.seed, tag)

        exp = EXPECTED[(grp, sub, snr)]
        ok = (abs(r['eer_a'] - exp[0]) <= VERIFY_TOL
              and abs(r['eer_b'] - exp[1]) <= VERIFY_TOL)
        r['verify'] = 'PASS' if ok else (
            f"FAIL (expect {exp[0]*100:.2f}/{exp[1]*100:.2f})")
        if not ok:
            verify_fail.append(tag)
        rows.append((grp, sub, snr, r, alpha))

    # ---- report ----
    lines = []
    hdr = ("| Group | Subset | SNR | GIVE EER | XEQ EER | ΔEER | CI | p | "
           "Status | Verify |")
    lines += [hdr, "|" + "---|" * 10]
    for grp, sub, snr, r, alpha in rows:
        if r is None:
            lines.append(f"| {grp} | {sub} | {snr} | ERROR |||||| FAIL |")
            continue
        # Significance = CI excludes zero. This is the percentile-bootstrap
        # test at level alpha and stays consistent with the reported CI; a
        # p-value floored at 2/n_boot can exceed alpha when n_boot is small.
        sig = (r['lo'] > 0) or (r['hi'] < 0)
        if grp == 1:
            status = "significant" if sig else "NOT significant"
        else:
            status = "not significant (null)" if not sig else "SIGNIFICANT"
        ci_pct = (1 - alpha) * 100
        lines.append(
            f"| {grp} | {sub} | {snr} | {r['eer_a']*100:.2f}% | "
            f"{r['eer_b']*100:.2f}% | {r['delta']*100:+.2f} pp | "
            f"[{r['lo']*100:+.2f}, {r['hi']*100:+.2f}] ({ci_pct:.2f}%) | "
            f"{r['p_str']} | {status} | {r['verify']} |")

    table = "\n".join(lines)
    print("\n" + "=" * 100)
    print(table)
    print("=" * 100)

    rpt = os.path.join(args.out_dir, "Significance_Test_Report.md")
    with open(rpt, "w", encoding="utf-8") as f:
        f.write("# Significance Testing Report\n\n")
        f.write(f"- Group 1: Bonferroni alpha = 0.05/6 = {g1_alpha:.5f}\n")
        f.write(f"- Group 2: uncorrected alpha = {g2_alpha}\n")
        f.write(f"- Paired cluster bootstrap over pairs, "
                f"N = {args.n_boot}, seed = {args.seed}\n")
        f.write("- ΔEER = GIVE − XEQ (negative = GIVE better)\n\n")
        f.write(table + "\n")
        if verify_fail:
            f.write(f"\n**VERIFICATION FAILED for {verify_fail}. "
                    "Do not use these results.**\n")
    print(f"\nReport -> {rpt}")

    if verify_fail:
        print(f"\n!!! VERIFICATION FAILED for {verify_fail}.\n"
              "!!! Point estimates do not match Table 1 -- do NOT use "
              "these results. Check score files / subset / SNR strings.")
        sys.exit(1)
    print("\nAll cells match Table 1. Results are usable.")


if __name__ == '__main__':
    main()