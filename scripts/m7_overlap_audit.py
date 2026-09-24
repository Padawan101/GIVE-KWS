#!/usr/bin/env python3
"""M7: Negative-pair phoneme overlap analysis & dataset composition audit.

Dual purpose (see M7_Overlap_Audit_Spec_v1.md):
  1. Attribution: determine whether Inset (eval_seen) EER consistently worse
     than Outset (eval_unseen) is caused by higher phonemic similarity among
     Inset negatives.
  2. Audit: the paper §3.1.3 claims ~25% of negatives are phonetically similar
     (≥50% shared phonemes), but LMDB `type` tags show only 0.12–0.18%
     hard_negative.  Measure actual composition.

Usage:
    python3 scripts/m7_overlap_audit.py \
        --scores_csv results/B2_dump_E1a/E1a_convex_epoch2_scores.csv \
        --lmdb_seen  ./local_data/lmdb_lip_roi/features_eval_seen \
        --lmdb_unseen ./local_data/lmdb_lip_roi/features_eval_unseen \
        --out_dir results/M7_overlap_audit \
        --p2_far_targets 0.01,0.05 \
        --seed 42
"""
import argparse
import os
import sys
import json
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import ks_2samp
from sklearn.metrics import roc_curve, roc_auc_score
from tabulate import tabulate

import lmdb
import msgpack
import msgpack_numpy
msgpack_numpy.patch()


# ============================================================
# Core overlap metrics (§2)
# ============================================================
def overlap_min(phn_a, phn_b):
    """Containment ratio: |set(a) ∩ set(b)| / min(|set(a)|, |set(b)|).

    This is the most reasonable operationalization of the paper's
    "share ≥50% of their phonemes" criterion.
    """
    sa, sb = set(phn_a), set(phn_b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / min(len(sa), len(sb))


def jaccard(phn_a, phn_b):
    """Jaccard index: |∩| / |∪|."""
    sa, sb = set(phn_a), set(phn_b)
    union = sa | sb
    if not union:
        return 0.0
    return len(sa & sb) / len(union)


# ============================================================
# Unit tests (§4.1) — run with --self_test
# ============================================================
def self_test():
    """Synthetic unit tests with known overlap values."""
    # Case 1: identical phoneme sets → overlap_min = 1.0, jaccard = 1.0
    a = ["AH0", "K", "S"]
    b = ["AH0", "K", "S"]
    assert abs(overlap_min(a, b) - 1.0) < 1e-9, f"Test 1 overlap_min failed: {overlap_min(a, b)}"
    assert abs(jaccard(a, b) - 1.0) < 1e-9, f"Test 1 jaccard failed: {jaccard(a, b)}"

    # Case 2: no overlap → 0.0
    a = ["AH0", "K"]
    b = ["IY0", "T"]
    assert abs(overlap_min(a, b) - 0.0) < 1e-9, f"Test 2 overlap_min failed"
    assert abs(jaccard(a, b) - 0.0) < 1e-9, f"Test 2 jaccard failed"

    # Case 3: partial overlap
    # a={AH0, K, S}, b={AH0, K, T, N}  →  ∩={AH0,K}=2, min(3,4)=3 → 2/3
    # jaccard = 2/5
    a = ["AH0", "K", "S"]
    b = ["AH0", "K", "T", "N"]
    assert abs(overlap_min(a, b) - 2.0/3.0) < 1e-9, f"Test 3 overlap_min failed: {overlap_min(a, b)}"
    assert abs(jaccard(a, b) - 2.0/5.0) < 1e-9, f"Test 3 jaccard failed: {jaccard(a, b)}"

    # Case 4: subset relationship → overlap_min = 1.0
    a = ["AH0", "K"]
    b = ["AH0", "K", "S", "T"]
    assert abs(overlap_min(a, b) - 1.0) < 1e-9, f"Test 4 overlap_min failed: {overlap_min(a, b)}"
    assert abs(jaccard(a, b) - 0.5) < 1e-9, f"Test 4 jaccard failed: {jaccard(a, b)}"

    # Case 5: integer-typed phoneme indices (common in LMDB)
    a = [1, 5, 10]
    b = [1, 5, 20, 30]
    assert abs(overlap_min(a, b) - 2.0/3.0) < 1e-9, f"Test 5 int overlap_min failed"
    assert abs(jaccard(a, b) - 2.0/5.0) < 1e-9, f"Test 5 int jaccard failed"

    # Case 6: empty list
    assert overlap_min([], [1, 2]) == 0.0
    assert jaccard([], []) == 0.0

    # Case 7: exactly 50% threshold
    # a={A, B}, b={A, C} → ∩={A}=1, min(2,2)=2 → 0.5
    a = ["A", "B"]
    b = ["A", "C"]
    assert abs(overlap_min(a, b) - 0.5) < 1e-9, f"Test 7 overlap_min failed"

    print("✅ All self-tests passed.")


# ============================================================
# LMDB reader — extract only phn_list + type + label per pair
# ============================================================
def read_lmdb_phn_data(lmdb_path, progress_label=""):
    """Read phoneme lists, type, and label from feature LMDB.

    Returns dict: pair_id → {anc_phn_list, com_phn_list, type, label}
    Skips pairs with missing phn_list and reports count.
    """
    env = lmdb.open(lmdb_path, readonly=True, lock=False,
                    readahead=True, meminit=False, subdir=True)
    records = {}
    skip_count = 0

    with env.begin(buffers=True) as txn:
        keys_raw = txn.get(b"__keys__")
        if keys_raw is None:
            print(f"  ⚠ __keys__ not found in {lmdb_path}")
            env.close()
            return records, 0
        keys = msgpack.unpackb(bytes(keys_raw), raw=False, strict_map_key=False)
        total = len(keys)
        print(f"  [{progress_label}] Reading {total} pairs from {os.path.basename(lmdb_path)} ...")

        t0 = time.time()
        for i, k in enumerate(keys):
            raw = txn.get(k.encode("ascii"))
            if raw is None:
                skip_count += 1
                continue
            fd = msgpack.unpackb(bytes(raw), raw=False, strict_map_key=False)

            anc_phn = fd.get("anc_phn_list", None)
            com_phn = fd.get("com_phn_list", None)
            if anc_phn is None or com_phn is None:
                skip_count += 1
                continue

            # Ensure list type (could be numpy array from msgpack_numpy)
            if hasattr(anc_phn, "tolist"):
                anc_phn = anc_phn.tolist()
            if hasattr(com_phn, "tolist"):
                com_phn = com_phn.tolist()

            records[k] = {
                "anc_phn_list": anc_phn,
                "com_phn_list": com_phn,
                "type": fd.get("type", "unknown"),
                "label": fd.get("label", -1),
            }

            if (i + 1) % 10000 == 0:
                elapsed = time.time() - t0
                rate = (i + 1) / elapsed
                eta = (total - i - 1) / rate
                print(f"    ... {i+1}/{total} ({rate:.0f} pairs/s, ETA {eta:.0f}s)")

    env.close()
    elapsed = time.time() - t0
    print(f"  [{progress_label}] Done: {len(records)} loaded, {skip_count} skipped "
          f"({elapsed:.1f}s)")
    return records, skip_count


# ============================================================
# EER helper
# ============================================================
def compute_eer(labels, scores):
    fpr, tpr, _ = roc_curve(labels, scores)
    fnr = 1 - tpr
    idx = np.nanargmin(np.abs(fnr - fpr))
    return (fpr[idx] + fnr[idx]) / 2.0


def find_threshold_by_far(labels, scores, target_far):
    neg_scores = scores[labels == 0]
    if len(neg_scores) == 0:
        return np.nan
    sorted_neg = np.sort(neg_scores)[::-1]
    idx = int(target_far * len(neg_scores))
    if idx >= len(sorted_neg):
        idx = len(sorted_neg) - 1
    return sorted_neg[idx]


# ============================================================
# M7a — Composition audit table
# ============================================================
def run_m7a(phn_data_seen, phn_data_unseen, out_dir):
    """Audit: compare LMDB `type` tag vs actual overlap >= 0.5."""
    print("\n=== M7a: Composition Audit ===")
    rows = []

    for subset_label, phn_data in [("inset (eval_seen)", phn_data_seen),
                                    ("outset (eval_unseen)", phn_data_unseen)]:
        negs = {k: v for k, v in phn_data.items() if v["label"] == 0}
        total_neg = len(negs)
        if total_neg == 0:
            print(f"  ⚠ No negatives found in {subset_label}")
            continue

        # Count by LMDB tag
        tag_hard = sum(1 for v in negs.values() if v["type"] in ("hard_negative", "diffspk_hardneg"))
        tag_easy = sum(1 for v in negs.values() if v["type"] in ("easy_negative", "diffspk_easyneg"))
        tag_other = total_neg - tag_hard - tag_easy

        # Actual measurement
        measured_ge50 = 0
        for v in negs.values():
            ov = overlap_min(v["anc_phn_list"], v["com_phn_list"])
            if ov >= 0.5:
                measured_ge50 += 1

        # Cross-tabulation: tag=hard AND measured>=0.5
        cross_hard_ge50 = 0
        cross_hard_lt50 = 0
        cross_easy_ge50 = 0
        cross_easy_lt50 = 0
        for v in negs.values():
            is_tag_hard = v["type"] in ("hard_negative", "diffspk_hardneg")
            is_ge50 = overlap_min(v["anc_phn_list"], v["com_phn_list"]) >= 0.5
            if is_tag_hard and is_ge50:
                cross_hard_ge50 += 1
            elif is_tag_hard and not is_ge50:
                cross_hard_lt50 += 1
            elif not is_tag_hard and is_ge50:
                cross_easy_ge50 += 1
            else:
                cross_easy_lt50 += 1

        rows.append({
            "subset": subset_label,
            "total_neg": total_neg,
            "tag_hard_count": tag_hard,
            "tag_hard_pct": f"{tag_hard/total_neg*100:.2f}%",
            "measured_ge50_count": measured_ge50,
            "measured_ge50_pct": f"{measured_ge50/total_neg*100:.2f}%",
            "paper_claimed": "~25%",
            "cross_tag_hard_AND_ge50": cross_hard_ge50,
            "cross_tag_hard_AND_lt50": cross_hard_lt50,
            "cross_tag_easy_AND_ge50": cross_easy_ge50,
            "cross_tag_easy_AND_lt50": cross_easy_lt50,
        })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "M7a_composition_audit.csv"), index=False)

    # Pretty-print
    print(tabulate(df, headers="keys", tablefmt="fancy_grid", showindex=False))

    # Judgement
    for _, row in df.iterrows():
        pct = float(row["measured_ge50_pct"].replace("%", ""))
        if pct > 15:
            print(f"  → {row['subset']}: measured ~{pct:.1f}% ≈ paper's 25% → "
                  f"tag semantics differ from paper definition (tag unreliable, use measured).")
        else:
            print(f"  → {row['subset']}: measured ~{pct:.1f}% ≪ 25% → "
                  f"distributed data differs from paper description.")

    return df


# ============================================================
# M7b — Distribution comparison (attribution main figure)
# ============================================================
def run_m7b(phn_data_seen, phn_data_unseen, out_dir):
    """Compare overlap_min distributions between inset and outset negatives."""
    print("\n=== M7b: Distribution Comparison (Attribution) ===")

    def get_neg_overlaps(phn_data):
        overlaps = []
        for v in phn_data.values():
            if v["label"] == 0:
                overlaps.append(overlap_min(v["anc_phn_list"], v["com_phn_list"]))
        return np.array(overlaps)

    ov_inset = get_neg_overlaps(phn_data_seen)
    ov_outset = get_neg_overlaps(phn_data_unseen)

    # Statistics
    stats = {}
    for label, ov in [("inset", ov_inset), ("outset", ov_outset)]:
        stats[label] = {
            "n": len(ov),
            "median": float(np.median(ov)),
            "mean": float(np.mean(ov)),
            "p90": float(np.percentile(ov, 90)),
            "ge50_pct": float(np.mean(ov >= 0.5) * 100),
        }

    # KS test
    ks_stat, ks_p = ks_2samp(ov_inset, ov_outset)
    stats["ks_stat"] = float(ks_stat)
    stats["ks_p_value"] = float(ks_p)

    print(f"  Inset negatives:  n={stats['inset']['n']}, "
          f"median={stats['inset']['median']:.4f}, "
          f"P90={stats['inset']['p90']:.4f}, "
          f"≥0.5={stats['inset']['ge50_pct']:.2f}%")
    print(f"  Outset negatives: n={stats['outset']['n']}, "
          f"median={stats['outset']['median']:.4f}, "
          f"P90={stats['outset']['p90']:.4f}, "
          f"≥0.5={stats['outset']['ge50_pct']:.2f}%")
    print(f"  KS test: D={ks_stat:.4f}, p={ks_p:.2e}")

    # Verdict
    if ks_p < 0.01 and stats["inset"]["median"] > stats["outset"]["median"]:
        verdict = ("CONFIRMED: Inset overlap distribution is significantly right-shifted "
                   "(KS p<0.01). The higher EER of Inset is attributable to denser "
                   "phonemic neighborhoods among seen vocabulary.")
    elif ks_p < 0.01:
        verdict = ("SIGNIFICANT DIFFERENCE detected (KS p<0.01) but inset median is NOT "
                   "higher — the attribution hypothesis is NOT supported in the expected direction.")
    else:
        verdict = ("NO significant difference (KS p≥0.01). The Inset/Outset EER gap "
                   "cannot be attributed to phoneme overlap differences.")
    stats["verdict"] = verdict
    print(f"  VERDICT: {verdict}")

    # Save stats
    with open(os.path.join(out_dir, "M7b_distribution_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)

    # Plot: histogram + CDF overlay
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Histogram
    bins = np.linspace(0, 1, 51)
    ax1.hist(ov_inset, bins=bins, alpha=0.5, label="Inset (eval_seen)",
             density=True, color="#2196F3")
    ax1.hist(ov_outset, bins=bins, alpha=0.5, label="Outset (eval_unseen)",
             density=True, color="#FF5722")
    ax1.axvline(x=0.5, color="gray", linestyle="--", alpha=0.7, label="threshold=0.5")
    ax1.set_xlabel("overlap_min")
    ax1.set_ylabel("Density")
    ax1.set_title("Negative-pair phoneme overlap distribution")
    ax1.legend()

    # CDF
    for label, ov, color in [("Inset", ov_inset, "#2196F3"),
                              ("Outset", ov_outset, "#FF5722")]:
        sorted_ov = np.sort(ov)
        cdf = np.arange(1, len(sorted_ov) + 1) / len(sorted_ov)
        ax2.plot(sorted_ov, cdf, label=label, color=color)
    ax2.axvline(x=0.5, color="gray", linestyle="--", alpha=0.7)
    ax2.set_xlabel("overlap_min")
    ax2.set_ylabel("CDF")
    ax2.set_title(f"CDF comparison (KS D={ks_stat:.4f}, p={ks_p:.2e})")
    ax2.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "M7b_overlap_distribution.pdf"))
    plt.savefig(os.path.join(out_dir, "M7b_overlap_distribution.png"), dpi=150)
    plt.close()

    return ov_inset, ov_outset, stats


# ============================================================
# M7c — Overlap × error effect (FA rate by overlap bin)
# ============================================================
def run_m7c(scores_df, phn_data_all, out_dir, far_targets):
    """Bin negatives by overlap_min, compute FA rate per bin × SNR."""
    print("\n=== M7c: Overlap × Error Effect ===")

    # Compute overlap for each negative pair in scores
    neg_df = scores_df[scores_df["label"] == 0].copy()

    # Map pair_id to overlap
    def get_overlap(pid):
        rec = phn_data_all.get(pid)
        if rec is None:
            return np.nan
        return overlap_min(rec["anc_phn_list"], rec["com_phn_list"])

    neg_df["overlap_min"] = neg_df["pair_id"].apply(get_overlap)
    neg_df = neg_df.dropna(subset=["overlap_min"])

    # Bins
    bin_edges = [0, 0.2, 0.4, 0.5, 0.7, 1.01]
    bin_labels = ["[0,.2)", "[.2,.4)", "[.4,.5)", "[.5,.7)", "[.7,1]"]
    neg_df["overlap_bin"] = pd.cut(neg_df["overlap_min"], bins=bin_edges,
                                    labels=bin_labels, right=False)

    # Compute P2 thresholds from clean data (across both subsets combined)
    clean_scores = scores_df[scores_df["snr"] == "clean"]
    p2_thresholds = {}
    for far in far_targets:
        p2_thresholds[far] = find_threshold_by_far(
            clean_scores["label"].values, clean_scores["score"].values, far)

    snr_order = ["clean", "5", "0", "-5", "-10"]
    rows = []

    for snr in snr_order:
        snr_df = neg_df[neg_df["snr"] == snr]
        if snr_df.empty:
            continue
        for bname in bin_labels:
            bin_df = snr_df[snr_df["overlap_bin"] == bname]
            if bin_df.empty:
                continue
            row = {
                "snr": snr,
                "overlap_bin": bname,
                "n_pairs": len(bin_df),
                "mean_score": float(bin_df["score"].mean()),
            }
            for far in far_targets:
                thr = p2_thresholds[far]
                fa_rate = float((bin_df["score"] >= thr).mean())
                row[f"FA_rate_FAR{far}"] = fa_rate
            rows.append(row)

    df_m7c = pd.DataFrame(rows)
    df_m7c.to_csv(os.path.join(out_dir, "M7c_overlap_effect.csv"), index=False)
    print(tabulate(df_m7c, headers="keys", tablefmt="fancy_grid", showindex=False))

    # Plot: FA rate by overlap bin, one line per SNR
    for far in far_targets:
        fig, ax = plt.subplots(figsize=(8, 5))
        for snr in snr_order:
            snr_rows = df_m7c[df_m7c["snr"] == snr]
            if snr_rows.empty:
                continue
            ax.plot(snr_rows["overlap_bin"], snr_rows[f"FA_rate_FAR{far}"],
                    marker="o", label=f"SNR={snr}")
        ax.set_xlabel("Negative pair overlap_min bin")
        ax.set_ylabel(f"False Alarm Rate (P2 threshold, target FAR={far})")
        ax.set_title(f"M7c: FA Rate by Phoneme Overlap (FAR target={far})")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"M7c_fa_by_overlap_FAR{far}.pdf"))
        plt.savefig(os.path.join(out_dir, f"M7c_fa_by_overlap_FAR{far}.png"), dpi=150)
        plt.close()

    return df_m7c


# ============================================================
# M7d — Sensitivity re-computation
# ============================================================
def run_m7d(scores_df, phn_data_all, out_dir, seed):
    """Re-compute EER after removing high-overlap negatives and after
    composition-matching outset to inset's overlap distribution."""
    print("\n=== M7d: Sensitivity Re-computation ===")
    rng = np.random.default_rng(seed)

    # Add overlap to all negatives
    df = scores_df.copy()

    def get_overlap(pid):
        rec = phn_data_all.get(pid)
        if rec is None:
            return np.nan
        if rec["label"] == 1:
            return np.nan  # positives don't need overlap
        return overlap_min(rec["anc_phn_list"], rec["com_phn_list"])

    df["overlap_min"] = df["pair_id"].apply(get_overlap)

    snr_order = ["clean", "5", "0", "-5", "-10"]
    rows = []

    for snr in snr_order:
        for subset_name in ["inset", "outset"]:
            df_sub = df[(df["snr"] == snr) & (df["subset"] == subset_name)]
            if df_sub.empty or len(df_sub["label"].unique()) < 2:
                continue

            labels = df_sub["label"].values
            scores_arr = df_sub["score"].values

            # Original EER
            eer_orig = compute_eer(labels, scores_arr)

            # --- Exclude overlap >= 0.5 negatives ---
            mask_keep = ~((df_sub["label"] == 0) & (df_sub["overlap_min"] >= 0.5))
            df_excl = df_sub[mask_keep]
            if len(df_excl["label"].unique()) >= 2:
                eer_excl = compute_eer(df_excl["label"].values, df_excl["score"].values)
            else:
                eer_excl = np.nan
            n_removed = int((~mask_keep).sum())

            rows.append({
                "snr": snr,
                "subset": subset_name,
                "eer_original": eer_orig,
                "eer_excl_ge50": eer_excl,
                "n_neg_removed": n_removed,
                "n_total_orig": len(df_sub),
                "n_total_excl": len(df_excl),
            })

    df_m7d = pd.DataFrame(rows)

    # --- Composition-matched re-computation ---
    # For each SNR: re-weight outset negatives to match inset overlap distribution
    # via histogram matching (subsampling)
    match_rows = []
    overlap_bins_match = np.linspace(0, 1, 21)  # 20 bins

    for snr in snr_order:
        df_in = df[(df["snr"] == snr) & (df["subset"] == "inset")]
        df_out = df[(df["snr"] == snr) & (df["subset"] == "outset")]
        if df_in.empty or df_out.empty:
            continue

        # Get negatives with valid overlap
        neg_in = df_in[(df_in["label"] == 0) & df_in["overlap_min"].notna()]
        neg_out = df_out[(df_out["label"] == 0) & df_out["overlap_min"].notna()]
        pos_out = df_out[df_out["label"] == 1]

        if neg_in.empty or neg_out.empty:
            continue

        # Inset overlap histogram (target)
        hist_in, _ = np.histogram(neg_in["overlap_min"].values, bins=overlap_bins_match)
        hist_in_norm = hist_in / hist_in.sum()

        # Outset: subsample within each bin to match inset proportions
        neg_out_binned = pd.cut(neg_out["overlap_min"], bins=overlap_bins_match,
                                labels=False, right=False)
        neg_out = neg_out.copy()
        neg_out["_bin"] = neg_out_binned

        # Target counts per bin (scale to total outset negatives but respect availability)
        target_total = len(neg_out)
        sampled_indices = []
        for b in range(len(overlap_bins_match) - 1):
            bin_mask = neg_out["_bin"] == b
            available = neg_out[bin_mask].index.tolist()
            target_n = int(hist_in_norm[b] * target_total)
            if target_n == 0 or len(available) == 0:
                continue
            # Subsample or oversample
            chosen = rng.choice(available, size=min(target_n, len(available)), replace=False)
            sampled_indices.extend(chosen.tolist())

        if not sampled_indices:
            continue

        neg_out_matched = neg_out.loc[sampled_indices]
        df_out_matched = pd.concat([pos_out, neg_out_matched])

        if len(df_out_matched["label"].unique()) < 2:
            continue

        eer_matched = compute_eer(df_out_matched["label"].values,
                                  df_out_matched["score"].values)
        eer_out_orig = compute_eer(df_out["label"].values if len(df_out["label"].unique()) >= 2
                                   else df_out["label"].values,
                                   df_out["score"].values)
        eer_in_orig = compute_eer(df_in["label"].values, df_in["score"].values)

        match_rows.append({
            "snr": snr,
            "inset_eer": eer_in_orig,
            "outset_eer_original": eer_out_orig,
            "outset_eer_matched": eer_matched,
            "gap_original": eer_in_orig - eer_out_orig,
            "gap_matched": eer_in_orig - eer_matched,
            "gap_reduction_pct": ((eer_in_orig - eer_out_orig) - (eer_in_orig - eer_matched))
                                  / max(abs(eer_in_orig - eer_out_orig), 1e-9) * 100
                                  if abs(eer_in_orig - eer_out_orig) > 1e-9 else 0,
            "n_outset_neg_matched": len(neg_out_matched),
        })

    df_match = pd.DataFrame(match_rows)

    # Save
    df_m7d.to_csv(os.path.join(out_dir, "M7d_sensitivity_exclusion.csv"), index=False)
    df_match.to_csv(os.path.join(out_dir, "M7d_sensitivity_matched.csv"), index=False)

    print("\n--- Exclusion results (remove overlap≥0.5 negatives) ---")
    print(tabulate(df_m7d, headers="keys", tablefmt="fancy_grid", showindex=False))

    print("\n--- Composition-matched results ---")
    if not df_match.empty:
        print(tabulate(df_match, headers="keys", tablefmt="fancy_grid", showindex=False))

        # Verdict
        avg_reduction = df_match["gap_reduction_pct"].mean()
        if avg_reduction > 50:
            print(f"\n  VERDICT: Composition matching reduces the inset-outset gap by "
                  f"{avg_reduction:.0f}% on average → attribution confirmed: "
                  f"\"The higher EER of in-vocabulary set is attributable to its "
                  f"negative pool's higher phonemic confusion density.\"")
        else:
            print(f"\n  VERDICT: Composition matching reduces gap by only {avg_reduction:.0f}% "
                  f"→ phoneme overlap is a partial but not dominant factor.")
    else:
        print("  (No matched results computed — insufficient data)")

    return df_m7d, df_match


# ============================================================
# Positive sanity check (§2 health check)
# ============================================================
def positive_health_check(phn_data):
    """Verify that positive pairs have overlap_min ≈ 1.0."""
    overlaps = []
    for v in phn_data.values():
        if v["label"] == 1:
            overlaps.append(overlap_min(v["anc_phn_list"], v["com_phn_list"]))

    if not overlaps:
        print("  ⚠ No positive pairs found — skipping health check.")
        return True

    ov = np.array(overlaps)
    median = np.median(ov)
    lt95 = np.mean(ov < 0.95) * 100
    print(f"  Positive overlap_min: median={median:.4f}, "
          f"mean={np.mean(ov):.4f}, <0.95 ratio={lt95:.1f}%")

    if median < 0.95:
        print("  ❌ HEALTH CHECK FAILED: positive pair median overlap < 0.95.")
        print("     This indicates a join error or phoneme list corruption.")
        return False

    print("  ✅ Positive health check passed.")
    return True


# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser(
        description="M7: Negative-pair phoneme overlap analysis & composition audit")
    parser.add_argument("--scores_csv", type=str, required=True,
                        help="Scores CSV from --dump_scores (must contain both inset & outset)")
    parser.add_argument("--lmdb_seen", type=str, required=True,
                        help="Path to features_eval_seen LMDB")
    parser.add_argument("--lmdb_unseen", type=str, required=True,
                        help="Path to features_eval_unseen LMDB")
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--p2_far_targets", type=str, default="0.01,0.05")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--modality", type=str, default="tva_va")
    parser.add_argument("--self_test", action="store_true",
                        help="Run synthetic unit tests and exit")
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return

    os.makedirs(args.out_dir, exist_ok=True)
    far_targets = [float(x) for x in args.p2_far_targets.split(",")]

    # Load scores
    print("Loading scores CSV ...")
    scores_df = pd.read_csv(args.scores_csv)
    scores_df["snr"] = (scores_df["snr"].astype(str)
                        .str.replace(" dB", "", regex=False).str.strip())
    scores_df = scores_df[scores_df["modality"] == args.modality]
    print(f"  {len(scores_df)} rows after modality filter ({args.modality})")

    n_inset = (scores_df["subset"] == "inset").sum()
    n_outset = (scores_df["subset"] == "outset").sum()
    print(f"  inset: {n_inset}, outset: {n_outset}")
    if n_inset == 0 or n_outset == 0:
        print("❌ ERROR: scores_csv must contain both inset and outset subsets.")
        sys.exit(1)

    # Load LMDB phoneme data
    print("\nLoading phoneme data from LMDB ...")
    phn_seen, skip_seen = read_lmdb_phn_data(args.lmdb_seen, "eval_seen")
    phn_unseen, skip_unseen = read_lmdb_phn_data(args.lmdb_unseen, "eval_unseen")

    if skip_seen > 0:
        print(f"  ⚠ {skip_seen} pairs skipped in eval_seen (missing phn_list)")
    if skip_unseen > 0:
        print(f"  ⚠ {skip_unseen} pairs skipped in eval_unseen (missing phn_list)")

    # Health check (§2)
    print("\n--- Positive pair health check ---")
    ok_seen = positive_health_check(phn_seen)
    ok_unseen = positive_health_check(phn_unseen)
    if not (ok_seen and ok_unseen):
        print("❌ Health check failed — aborting. Fix data pipeline first.")
        sys.exit(1)

    # Merge for pair_id lookup
    phn_all = {**phn_seen, **phn_unseen}

    # M7a
    df_m7a = run_m7a(phn_seen, phn_unseen, args.out_dir)

    # M7b
    ov_inset, ov_outset, stats_b = run_m7b(phn_seen, phn_unseen, args.out_dir)

    # M7c
    df_m7c = run_m7c(scores_df, phn_all, args.out_dir, far_targets)

    # M7d
    df_m7d, df_match = run_m7d(scores_df, phn_all, args.out_dir, args.seed)

    print("\n" + "=" * 60)
    print("M7 analysis complete. Outputs written to:", args.out_dir)
    print("=" * 60)


if __name__ == "__main__":
    main()
