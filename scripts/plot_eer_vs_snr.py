#!/usr/bin/env python3
"""
EER vs SNR figure for ICASSP 2027 paper (Figure 2).

Plots four systems (2 encoders × 2 fusion methods) across five SNR conditions,
with an arrow showing the effective SNR gain of injection over masking.

Usage:
  python3 scripts/plot_eer_vs_snr.py \\
      --scores_give_avh  results/E1a_convex_base/test_ep2/E1a_convex_base_epoch2_scores.csv \\
      --scores_xeq_avh   results/E0_original_base/test_ep2/E0_original_base_epoch2_scores.csv \\
      --scores_give_cnn   results/E5_cnn_flamingo/test_ep2/E5_cnn_flamingo_epoch2_scores.csv \\
      --scores_xeq_cnn   results/E0_prior_fixed/test_ep2/E0_prior_fixed_epoch2_scores.csv
"""

import os
import sys
import argparse
import csv

# Single-threaded BLAS
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

# Must set matplotlib backend BEFORE importing pyplot
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullFormatter
from matplotlib.lines import Line2D

# --- Import shared functions ---
_script_dir = os.path.dirname(os.path.abspath(__file__))
if _script_dir not in sys.path:
    sys.path.insert(0, _script_dir)

from run_significance_test import compute_eer, load_scores, filter_subset, build_matrix  # noqa: E402
from effective_snr_gain import interp_snr_gain  # noqa: E402

# ── Constants ────────────────────────────────────────────────────────────────

ALL_SNRS = ['clean', '5', '0', '-5', '-10']
NUM_SNRS = ['-10', '-5', '0', '5']  # ascending dB

# Verification table (EER as fractions): (system_label, subset, snr) → EER
EXPECTED = {
    # GIVE-KWS (AV-HuBERT) = E1a_convex_base
    ('GIVE-AVH', 'outset', 'clean'): 0.0491,
    ('GIVE-AVH', 'outset', 'avg'):   0.0687,
    ('GIVE-AVH', 'outset', '-10'):   0.0901,
    ('GIVE-AVH', 'inset',  'clean'): 0.0792,
    ('GIVE-AVH', 'inset',  'avg'):   0.1075,
    ('GIVE-AVH', 'inset',  '-10'):   0.1396,
    # XEQ-Matcher (AV-HuBERT) = E0_original_base
    ('XEQ-AVH',  'outset', 'clean'): 0.0525,
    ('XEQ-AVH',  'outset', 'avg'):   0.0743,
    ('XEQ-AVH',  'outset', '-10'):   0.1014,
    ('XEQ-AVH',  'inset',  'clean'): 0.1009,
    ('XEQ-AVH',  'inset',  'avg'):   0.1407,
    ('XEQ-AVH',  'inset',  '-10'):   0.1867,
    # GIVE-KWS (CNN-ResNet) = E5_cnn_flamingo
    ('GIVE-CNN', 'outset', 'clean'): 0.0680,
    ('GIVE-CNN', 'outset', 'avg'):   0.1797,
    ('GIVE-CNN', 'outset', '-10'):   0.3313,
    ('GIVE-CNN', 'inset',  'clean'): 0.1308,
    ('GIVE-CNN', 'inset',  'avg'):   0.2210,
    ('GIVE-CNN', 'inset',  '-10'):   0.3318,
    # XEQ-Matcher (CNN-ResNet) = E0_prior_fixed
    ('XEQ-CNN',  'outset', 'clean'): 0.0737,
    ('XEQ-CNN',  'outset', 'avg'):   0.1846,
    ('XEQ-CNN',  'outset', '-10'):   0.3319,
    ('XEQ-CNN',  'inset',  'clean'): 0.1337,
    ('XEQ-CNN',  'inset',  'avg'):   0.2239,
    ('XEQ-CNN',  'inset',  '-10'):   0.3352,
}
VERIFY_TOL = 5e-4


# ── Helpers ──────────────────────────────────────────────────────────────────

def compute_all_eers(df, subset):
    """Compute EER for each SNR condition. Returns dict snr → EER (fraction)."""
    sub_df = filter_subset(df, subset)
    # build_matrix against itself, just to get aligned (pair × snr) matrix
    lab, M, _, dropped = build_matrix(sub_df, sub_df, ALL_SNRS)
    assert dropped == 0, f"dropped={dropped} pairs — pair set is incomplete"
    full = np.arange(len(lab))
    eers = {}
    for j, snr in enumerate(ALL_SNRS):
        eers[snr] = compute_eer(lab[full], M[full, j])
    eers['avg'] = float(np.mean(list(eers.values())))
    return eers


def verify(sys_label, eers, subset):
    """Check clean / avg / -10 against Table 1. Returns list of failures."""
    fails = []
    for snr_key in ('clean', 'avg', '-10'):
        key = (sys_label, subset, snr_key)
        if key not in EXPECTED:
            continue
        expected = EXPECTED[key]
        actual = eers[snr_key]
        if abs(actual - expected) > VERIFY_TOL:
            fails.append(f"  {key}: expected {expected*100:.2f}%, "
                         f"got {actual*100:.2f}%")
    return fails


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="EER-vs-SNR figure (Fig. 2)")
    ap.add_argument('--scores_give_avh', required=True,
                    help='GIVE-KWS, AV-HuBERT (E1a_convex_base)')
    ap.add_argument('--scores_xeq_avh', required=True,
                    help='XEQ-Matcher, AV-HuBERT (E0_original_base)')
    ap.add_argument('--scores_give_cnn', required=True,
                    help='GIVE-KWS, CNN-ResNet (E5_cnn_flamingo)')
    ap.add_argument('--scores_xeq_cnn', required=True,
                    help='XEQ-Matcher, CNN-ResNet (E0_prior_fixed)')
    ap.add_argument('--subset', default='outset',
                    choices=['outset', 'inset'],
                    help='Eval split (default: outset for paper)')
    ap.add_argument('--out_dir', default='./figures')
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    subset = args.subset

    # ── Load & compute ───────────────────────────────────────────────────
    print("Loading score files ...", flush=True)
    systems = [
        ('GIVE-AVH', args.scores_give_avh),
        ('XEQ-AVH',  args.scores_xeq_avh),
        ('GIVE-CNN', args.scores_give_cnn),
        ('XEQ-CNN',  args.scores_xeq_cnn),
    ]

    all_eers = {}
    all_verify_fails = []
    for sys_label, path in systems:
        df = load_scores(path)
        eers = compute_all_eers(df, subset)
        all_eers[sys_label] = eers

        fails = verify(sys_label, eers, subset)
        if fails:
            print(f"\n  ✗ {sys_label}:")
            for f in fails:
                print(f)
            all_verify_fails.extend(fails)
        else:
            print(f"  ✓ {sys_label}")

    if all_verify_fails:
        print("\n" + "!" * 70)
        print("VERIFICATION FAILED. Aborting — no figure produced.")
        print("!" * 70)
        sys.exit(1)
    print("\nAll verifications passed.\n")

    # Print EER table for reference
    print(f"EER values ({subset}):")
    print(f"{'System':<15s}", end="")
    for s in ALL_SNRS:
        print(f"  {s:>7s}", end="")
    print(f"  {'avg':>7s}")
    for sys_label in ['GIVE-AVH', 'XEQ-AVH', 'GIVE-CNN', 'XEQ-CNN']:
        e = all_eers[sys_label]
        print(f"{sys_label:<15s}", end="")
        for s in ALL_SNRS:
            print(f"  {e[s]*100:7.2f}", end="")
        print(f"  {e['avg']*100:7.2f}")
    print()

    # ── Compute arrow (effective SNR gain) ───────────────────────────────
    xeq_avh_numeric = np.array([all_eers['XEQ-AVH'][s] for s in NUM_SNRS])
    give_avh_m10 = all_eers['GIVE-AVH']['-10']
    delta, status, warn = interp_snr_gain(xeq_avh_numeric, give_avh_m10)
    if status == 'exact':
        s_star = -10.0 + delta
        gain_db = delta
    else:
        print(f"WARNING: SNR gain status = '{status}' — expected 'exact' "
              f"for Eval-blind AV-HuBERT comparison. Arrow may be wrong.")
        s_star = 5.0  # fallback
        gain_db = 15.0
    print(f"Effective SNR gain: {gain_db:.1f} dB (s* = {s_star:.1f} dB)\n")

    # ── Set up matplotlib ────────────────────────────────────────────────
    # Font: prefer Times New Roman, fall back to STIXGeneral
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'STIXGeneral', 'DejaVu Serif'],
        'mathtext.fontset': 'stix',
        'font.size': 9,
        'pdf.fonttype': 42,   # TrueType embedding (no Type 3)
        'ps.fonttype': 42,
        'axes.linewidth': 0.5,
        'xtick.major.width': 0.4,
        'ytick.major.width': 0.4,
        'xtick.major.pad': 2,
        'ytick.major.pad': 2,
    })

    fig, ax = plt.subplots(figsize=(3.3, 1.75))

    # ── x-axis mapping ───────────────────────────────────────────────────
    # Numeric SNRs at positions 0,1,2,3 (-10,-5,0,5 dB); clean at 4.3
    snr_to_x = {'-10': 0, '-5': 1, '0': 2, '5': 3, 'clean': 4.3}
    x_numeric = [snr_to_x[s] for s in NUM_SNRS]  # [0,1,2,3]
    x_clean = snr_to_x['clean']

    # ── Curve specs ──────────────────────────────────────────────────────
    blue = '#1f5fa8'
    red = '#b0473f'
    lw = 1.1
    ms = 3.2
    mew = 0.9

    curve_specs = [
        ('GIVE-AVH', blue, '-',  'o', 'GIVE-KWS, AV-HuBERT'),
        ('XEQ-AVH',  blue, '--', 's', 'XEQ-Matcher, AV-HuBERT'),
        ('GIVE-CNN', red,  '-',  'o', 'GIVE-KWS, CNN-ResNet'),
        ('XEQ-CNN',  red,  '--', 's', 'XEQ-Matcher, CNN-ResNet'),
    ]

    for sys_label, color, ls, marker, _ in curve_specs:
        eers = all_eers[sys_label]
        # Numeric SNR points: connect with line
        y_num = [eers[s] * 100 for s in NUM_SNRS]
        ax.plot(x_numeric, y_num, color=color, ls=ls, lw=lw,
                marker=marker, ms=ms, mfc='white', mew=mew, zorder=3)
        # Clean point: marker only, no line connection
        y_clean = eers['clean'] * 100
        ax.plot(x_clean, y_clean, color=color, ls='none',
                marker=marker, ms=ms, mfc='white', mew=mew, zorder=3)

    # ── Separator line between numeric SNRs and clean ────────────────────
    ax.axvline(x=3.65, color='0.7', lw=0.5, zorder=1)

    # ── Horizontal dotted line: GIVE-AVH at -10 dB ──────────────────────
    y_ref = give_avh_m10 * 100
    ax.axhline(y=y_ref, color='0.4', lw=0.6, ls=':', zorder=2)

    # ── Arrow: effective SNR gain ────────────────────────────────────────
    if status == 'exact':
        x_arrow_end = (s_star + 10.0) / 5.0  # convert dB to x position
        ax.annotate(
            '', xy=(x_arrow_end, y_ref), xytext=(0, y_ref),
            arrowprops=dict(
                arrowstyle='<->',
                color='0.25',
                lw=0.9,
                shrinkA=0, shrinkB=0,
            ),
            zorder=4,
        )
        # Label above arrow midpoint
        x_mid = (0 + x_arrow_end) / 2.0
        # In log scale, 1.25 × y_ref places the label above the line
        y_label = y_ref * 1.25
        ax.text(x_mid, y_label, f"{gain_db:.1f} dB",
                ha='center', va='bottom', fontsize=9, color='0.15')

    # ── x-axis ───────────────────────────────────────────────────────────
    ax.set_xlim(-0.3, 4.6)
    ax.set_xticks([0, 1, 2, 3, 4.3])
    ax.set_xticklabels(['$-10$', '$-5$', '0', '5', 'clean'])
    ax.set_xlabel('SNR (dB)', labelpad=1)

    # ── y-axis (log scale) ───────────────────────────────────────────────
    ax.set_yscale('log')
    ax.set_ylim(4.3, 37)

    # Major ticks at 5, 10, 20, 30
    ax.yaxis.set_major_locator(FixedLocator([5, 10, 20, 30]))
    ax.yaxis.set_major_formatter(FixedFormatter(['5', '10', '20', '30']))
    # Kill minor tick labels (prevent 4×10¹ etc.)
    ax.yaxis.set_minor_formatter(NullFormatter())

    ax.set_ylabel('EER (%)', labelpad=1)

    # ── Grid: only horizontal at major ticks ─────────────────────────────
    ax.grid(axis='y', which='major', lw=0.3, color='0.87', zorder=0)
    ax.grid(axis='x', visible=False)

    # ── Legend: 2×2 proxy artists ────────────────────────────────────────
    proxy_avh = Line2D([0], [0], color=blue, lw=lw, label='AV-HuBERT')
    proxy_cnn = Line2D([0], [0], color=red,  lw=lw, label='CNN-ResNet')
    proxy_give = Line2D([0], [0], color='black', lw=lw, ls='-',
                        marker='o', ms=ms, mfc='white', mew=mew,
                        label='GIVE')
    proxy_mask = Line2D([0], [0], color='black', lw=lw, ls='--',
                        marker='s', ms=ms, mfc='white', mew=mew,
                        label='Mask')

    ax.legend(handles=[proxy_avh, proxy_cnn, proxy_give, proxy_mask],
              ncol=2, loc='upper right', frameon=False,
              labelspacing=0.2, borderaxespad=0.1,
              handlelength=1.8, columnspacing=0.7, fontsize=9)

    # ── Save ─────────────────────────────────────────────────────────────
    fig.tight_layout(pad=0.2)

    pdf_path = os.path.join(args.out_dir, 'eer_vs_snr.pdf')
    png_path = os.path.join(args.out_dir, 'eer_vs_snr.png')
    csv_path = os.path.join(args.out_dir, 'eer_vs_snr_data.csv')

    fig.savefig(pdf_path, dpi=300)
    fig.savefig(png_path, dpi=220)
    print(f"PDF → {pdf_path}")
    print(f"PNG → {png_path}")

    # ── CSV: all EER values + gain ───────────────────────────────────────
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['system', 'subset'] + ALL_SNRS + ['avg'])
        for sys_label in ['GIVE-AVH', 'XEQ-AVH', 'GIVE-CNN', 'XEQ-CNN']:
            e = all_eers[sys_label]
            w.writerow([sys_label, subset] +
                       [f"{e[s]*100:.2f}" for s in ALL_SNRS] +
                       [f"{e['avg']*100:.2f}"])
        w.writerow([])
        if status == 'exact':
            w.writerow(['s_star_dB', f"{s_star:.2f}"])
            w.writerow(['gain_dB', f"{gain_db:.2f}"])
        else:
            w.writerow(['s_star_dB', 'NA'])
            w.writerow(['gain_dB', 'NA'])
        w.writerow(['gain_status', status])

    print(f"CSV → {csv_path}")
    plt.close(fig)


if __name__ == '__main__':
    main()
