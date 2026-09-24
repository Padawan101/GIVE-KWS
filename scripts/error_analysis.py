import argparse
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import norm
from sklearn.metrics import roc_curve, roc_auc_score
from tabulate import tabulate
import lmdb
import msgpack
import msgpack_numpy
msgpack_numpy.patch()

def compute_eer(label, pred):
    fpr, tpr, threshold = roc_curve(label, pred)
    fnr = 1 - tpr
    eer_idx = np.nanargmin(np.absolute((fnr - fpr)))
    return (fpr[eer_idx] + fnr[eer_idx]) / 2.0

def find_threshold_by_far(labels, scores, target_far):
    neg_scores = scores[labels == 0]
    if len(neg_scores) == 0:
        return np.nan
    if 1.0 / len(neg_scores) > target_far:
        print(f"Warning: Insufficient negative samples ({len(neg_scores)}) to reliably estimate FAR={target_far}.")
    sorted_neg = np.sort(neg_scores)[::-1]
    idx = int(target_far * len(neg_scores))
    if idx >= len(sorted_neg):
        idx = len(sorted_neg) - 1
    return sorted_neg[idx]

def compute_frr(labels, scores, threshold):
    pos_scores = scores[labels == 1]
    if len(pos_scores) == 0:
        return np.nan
    return np.mean(pos_scores < threshold)
    
def compute_far(labels, scores, threshold):
    neg_scores = scores[labels == 0]
    if len(neg_scores) == 0:
        return np.nan
    return np.mean(neg_scores >= threshold)

def get_ci(data, alpha=0.05):
    if len(data) == 0:
        return np.nan, np.nan
    return np.percentile(data, [100 * alpha / 2, 100 * (1 - alpha / 2)])

def plot_m1(df, out_dir, snr_order, p2_thresholds, far_targets):
    for snr in snr_order:
        df_snr = df[df['snr'] == str(snr)]
        if df_snr.empty:
            continue
        plt.figure(figsize=(10, 6))
        sns.histplot(data=df_snr, x='score', hue='label', bins=50, kde=True, 
                     palette={0: 'blue', 1: 'red'}, alpha=0.5)
        
        colors = ['green', 'purple', 'orange']
        for idx, far in enumerate(far_targets):
            if far in p2_thresholds:
                plt.axvline(x=p2_thresholds[far], color=colors[idx % len(colors)], 
                            linestyle='--', label=f'P2 Thr (FAR={far})')
        plt.title(f'Score Distribution - SNR: {snr}')
        if plt.gca().get_legend_handles_labels()[1]:
            plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f'M1_dist_{snr}.pdf'))
        plt.savefig(os.path.join(out_dir, f'M1_dist_{snr}.png'))
        plt.close()

def plot_m2(df_a, df_b, out_dir, snr_order, run_a_name, run_b_name=None):
    for snr in snr_order:
        plt.figure(figsize=(8, 8))
        
        def add_curve(df, name):
            df_snr = df[df['snr'] == str(snr)]
            if df_snr.empty:
                return
            fpr, tpr, _ = roc_curve(df_snr['label'], df_snr['score'])
            fnr = 1 - tpr
            # Remove 0 and 1 for probit
            valid = (fpr > 0) & (fpr < 1) & (fnr > 0) & (fnr < 1)
            fpr, fnr = fpr[valid], fnr[valid]
            
            probit_fpr = norm.ppf(fpr)
            probit_fnr = norm.ppf(fnr)
            plt.plot(probit_fpr, probit_fnr, label=name)
        
        add_curve(df_a, run_a_name)
        if df_b is not None:
            add_curve(df_b, run_b_name)
            
        plt.title(f'DET Curve (Probit Scale) - SNR: {snr}')
        ticks = [0.01, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.99]
        tick_locs = norm.ppf(ticks)
        plt.xticks(tick_locs, [str(t) for t in ticks])
        plt.yticks(tick_locs, [str(t) for t in ticks])
        plt.xlabel('False Alarm Rate')
        plt.ylabel('False Reject Rate')
        plt.grid(True, linestyle=':')
        if plt.gca().get_legend_handles_labels()[1]:
            plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f'M2_det_{snr}.pdf'))
        plt.savefig(os.path.join(out_dir, f'M2_det_{snr}.png'))
        plt.close()

def run_bootstrap(df, n_bootstrap, seed, far_targets, p2_thresholds):
    rng = np.random.default_rng(seed)
    n = len(df)
    results = {
        'eer': [],
    }
    for far in far_targets:
        results[f'p1_frr_{far}'] = []
        results[f'p2_frr_{far}'] = []
        
    for _ in range(n_bootstrap):
        idx = rng.choice(n, n, replace=True)
        sample_scores = df['score'].values[idx]
        sample_labels = df['label'].values[idx]
        
        if len(np.unique(sample_labels)) < 2:
            continue
            
        eer = compute_eer(sample_labels, sample_scores)
        results['eer'].append(eer)
        
        for far in far_targets:
            # P1
            thr_p1 = find_threshold_by_far(sample_labels, sample_scores, far)
            frr_p1 = compute_frr(sample_labels, sample_scores, thr_p1)
            results[f'p1_frr_{far}'].append(frr_p1)
            
            # P2
            if far in p2_thresholds:
                frr_p2 = compute_frr(sample_labels, sample_scores, p2_thresholds[far])
                results[f'p2_frr_{far}'].append(frr_p2)
                
    return results

def run_paired_bootstrap(df_a, df_b, n_bootstrap, seed, far_targets, p2_thr_a, p2_thr_b):
    merged = pd.merge(df_a, df_b, on=['pair_id', 'label', 'snr', 'subset', 'modality'], suffixes=('_a', '_b'))
    rng = np.random.default_rng(seed)
    n = len(merged)
    
    results = {'delta_eer': []}
    for far in far_targets:
        results[f'delta_p1_frr_{far}'] = []
        results[f'delta_p2_frr_{far}'] = []
        
    for _ in range(n_bootstrap):
        idx = rng.choice(n, n, replace=True)
        scores_a = merged['score_a'].values[idx]
        scores_b = merged['score_b'].values[idx]
        labels = merged['label'].values[idx]
        
        if len(np.unique(labels)) < 2: continue
            
        eer_a = compute_eer(labels, scores_a)
        eer_b = compute_eer(labels, scores_b)
        results['delta_eer'].append(eer_b - eer_a) # B - A
        
        for far in far_targets:
            thr_p1_a = find_threshold_by_far(labels, scores_a, far)
            frr_p1_a = compute_frr(labels, scores_a, thr_p1_a)
            thr_p1_b = find_threshold_by_far(labels, scores_b, far)
            frr_p1_b = compute_frr(labels, scores_b, thr_p1_b)
            results[f'delta_p1_frr_{far}'].append(frr_p1_b - frr_p1_a)
            
            if far in p2_thr_a and far in p2_thr_b:
                frr_p2_a = compute_frr(labels, scores_a, p2_thr_a[far])
                frr_p2_b = compute_frr(labels, scores_b, p2_thr_b[far])
                results[f'delta_p2_frr_{far}'].append(frr_p2_b - frr_p2_a)
                
    return results

def get_lmdb_keywords(lmdb_dir, pair_ids):
    keyword_map = {}
    if not lmdb_dir or not os.path.exists(lmdb_dir):
        print("Warning: LMDB dir not found, skipping keyword extraction.")
        return keyword_map
        
    try:
        env = lmdb.open(lmdb_dir, readonly=True, lock=False, readahead=False, meminit=False, subdir=True)
        with env.begin() as txn:
            for pid in set(pair_ids):
                if str(pid) == 'unknown':
                    continue
                raw = txn.get(str(pid).encode("ascii"))
                if raw is not None:
                    fd = msgpack.unpackb(raw, raw=False, strict_map_key=False)
                    anc_phn_list = fd.get("anc_phn_list", [])
                    keyword_map[pid] = " ".join(map(str, anc_phn_list))
    except Exception as e:
        print(f"Error reading LMDB: {e}")
        
    return keyword_map

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--scores_a', type=str, required=True)
    parser.add_argument('--scores_b', type=str, default=None)
    parser.add_argument('--far_targets', type=str, default='0.01,0.05')
    parser.add_argument('--subset', type=str, default='outset')
    parser.add_argument('--modality', type=str, default='tva_va')
    parser.add_argument('--n_bootstrap', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--out_dir', type=str, required=True)
    parser.add_argument('--lmdb_dir', type=str, default='')
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    far_targets = [float(x) for x in args.far_targets.split(',')]
    
    df_a = pd.read_csv(args.scores_a)
    df_a['snr'] = df_a['snr'].astype(str).str.replace(' dB', '', regex=False).str.strip()
    df_a = df_a[(df_a['subset'] == args.subset) & (df_a['modality'] == args.modality)]
    
    df_b = None
    if args.scores_b:
        df_b = pd.read_csv(args.scores_b)
        df_b['snr'] = df_b['snr'].astype(str).str.replace(' dB', '', regex=False).str.strip()
        df_b = df_b[(df_b['subset'] == args.subset) & (df_b['modality'] == args.modality)]
        
    snr_order = ['clean', '5', '0', '-5', '-10']
    
    # Calculate P2 thresholds on 'clean'
    def get_p2_thresholds(df):
        df_clean = df[df['snr'] == 'clean']
        if df_clean.empty:
            print("Error: 'clean' SNR not found in data. P2 policy relies on clean.")
            sys.exit(1)
        p2_thr = {}
        for far in far_targets:
            p2_thr[far] = find_threshold_by_far(df_clean['label'].values, df_clean['score'].values, far)
        return p2_thr
        
    p2_thr_a = get_p2_thresholds(df_a)
    p2_thr_b = get_p2_thresholds(df_b) if df_b is not None else None
    
    run_a_name = os.path.basename(args.scores_a).split('_')[0]
    run_b_name = os.path.basename(args.scores_b).split('_')[0] if args.scores_b else None
    
    # M1 & M2
    plot_m1(df_a, args.out_dir, snr_order, p2_thr_a, far_targets)
    plot_m2(df_a, df_b, args.out_dir, snr_order, run_a_name, run_b_name)
    
    # M3 & M4 calculations
    m3_rows = []
    
    m4_data_a = {far: {'snr': [], 'frr': [], 'far': [], 'frr_lower': [], 'frr_upper': []} for far in far_targets}
    m4_data_b = {far: {'snr': [], 'frr': [], 'far': [], 'frr_lower': [], 'frr_upper': []} for far in far_targets} if df_b is not None else None

    def process_system(df, p2_thr, sys_name, m4_data):
        for snr in snr_order:
            df_snr = df[df['snr'] == snr]
            if df_snr.empty:
                continue
                
            labels = df_snr['label'].values
            scores = df_snr['score'].values
            
            auc = roc_auc_score(labels, scores)
            eer = compute_eer(labels, scores)
            
            # Run bootstrap
            bs_res = run_bootstrap(df_snr, args.n_bootstrap, args.seed, far_targets, p2_thr)
            eer_ci = get_ci(bs_res['eer'])
            
            for far in far_targets:
                # P1
                thr_p1 = find_threshold_by_far(labels, scores, far)
                frr_p1 = compute_frr(labels, scores, thr_p1)
                p1_ci = get_ci(bs_res[f'p1_frr_{far}'])
                
                m3_rows.append({
                    'System': sys_name, 'SNR': snr, 'Policy': 'P1', 'FAR_Target': far,
                    'FRR': frr_p1, 'FRR_CI_Lower': p1_ci[0], 'FRR_CI_Upper': p1_ci[1],
                    'EER': eer, 'EER_CI_Lower': eer_ci[0], 'EER_CI_Upper': eer_ci[1], 'AUC': auc
                })
                
                # P2
                thr_p2 = p2_thr[far]
                frr_p2 = compute_frr(labels, scores, thr_p2)
                far_p2 = compute_far(labels, scores, thr_p2)
                p2_ci = get_ci(bs_res[f'p2_frr_{far}'])
                
                m3_rows.append({
                    'System': sys_name, 'SNR': snr, 'Policy': 'P2', 'FAR_Target': far,
                    'FRR': frr_p2, 'FRR_CI_Lower': p2_ci[0], 'FRR_CI_Upper': p2_ci[1],
                    'EER': eer, 'EER_CI_Lower': eer_ci[0], 'EER_CI_Upper': eer_ci[1], 'AUC': auc
                })
                
                m4_data[far]['snr'].append(snr)
                m4_data[far]['frr'].append(frr_p2)
                m4_data[far]['far'].append(far_p2)
                m4_data[far]['frr_lower'].append(p2_ci[0])
                m4_data[far]['frr_upper'].append(p2_ci[1])

    process_system(df_a, p2_thr_a, run_a_name, m4_data_a)
    if df_b is not None:
        process_system(df_b, p2_thr_b, run_b_name, m4_data_b)
        
        # Bonferroni correction for paired tests
        n_comparisons = len(snr_order) * len(far_targets)
        corrected_alpha = 0.05 / n_comparisons
        print(f"Applied Bonferroni correction for {n_comparisons} comparisons (alpha={corrected_alpha:.4f})")

        for snr in snr_order:
            df_snr_a = df_a[df_a['snr'] == snr]
            df_snr_b = df_b[df_b['snr'] == snr]
            if df_snr_a.empty or df_snr_b.empty: continue
            
            bs_res = run_paired_bootstrap(df_snr_a, df_snr_b, args.n_bootstrap, args.seed, far_targets, p2_thr_a, p2_thr_b)
            eer_ci = get_ci(bs_res['delta_eer'], alpha=corrected_alpha)
            
            for far in far_targets:
                p1_ci = get_ci(bs_res[f'delta_p1_frr_{far}'], alpha=corrected_alpha)
                m3_rows.append({
                    'System': f"{run_b_name} - {run_a_name}", 'SNR': snr, 'Policy': 'P1', 'FAR_Target': far,
                    'FRR': np.mean(bs_res[f'delta_p1_frr_{far}']), 'FRR_CI_Lower': p1_ci[0], 'FRR_CI_Upper': p1_ci[1],
                    'EER': np.mean(bs_res['delta_eer']), 'EER_CI_Lower': eer_ci[0], 'EER_CI_Upper': eer_ci[1], 'AUC': '-'
                })
                
                p2_ci = get_ci(bs_res[f'delta_p2_frr_{far}'], alpha=corrected_alpha)
                m3_rows.append({
                    'System': f"{run_b_name} - {run_a_name}", 'SNR': snr, 'Policy': 'P2', 'FAR_Target': far,
                    'FRR': np.mean(bs_res[f'delta_p2_frr_{far}']), 'FRR_CI_Lower': p2_ci[0], 'FRR_CI_Upper': p2_ci[1],
                    'EER': np.mean(bs_res['delta_eer']), 'EER_CI_Lower': eer_ci[0], 'EER_CI_Upper': eer_ci[1], 'AUC': '-'
                })
        
    # Output M3
    df_m3 = pd.DataFrame(m3_rows)
    df_m3.to_csv(os.path.join(args.out_dir, 'M3_operating_points.csv'), index=False)
    with open(os.path.join(args.out_dir, 'M3_operating_points.md'), 'w') as f:
        f.write(tabulate(df_m3, headers='keys', tablefmt='pipe', showindex=False))

    # Output M4
    for far in far_targets:
        plt.figure(figsize=(10, 6))
        
        snr_labels = m4_data_a[far]['snr']
        x = np.arange(len(snr_labels))
        
        plt.plot(x, m4_data_a[far]['frr'], 'o-', label=f'{run_a_name} FRR', color='blue')
        plt.fill_between(x, m4_data_a[far]['frr_lower'], m4_data_a[far]['frr_upper'], color='blue', alpha=0.2)
        plt.plot(x, m4_data_a[far]['far'], 'x--', label=f'{run_a_name} FAR', color='blue', alpha=0.6)
        
        if m4_data_b is not None:
            plt.plot(x, m4_data_b[far]['frr'], 'o-', label=f'{run_b_name} FRR', color='red')
            plt.fill_between(x, m4_data_b[far]['frr_lower'], m4_data_b[far]['frr_upper'], color='red', alpha=0.2)
            plt.plot(x, m4_data_b[far]['far'], 'x--', label=f'{run_b_name} FAR', color='red', alpha=0.6)
            
        plt.xticks(x, snr_labels)
        plt.xlabel('SNR')
        plt.ylabel('Rate')
        plt.title(f'Asymmetry Curve (P2, FAR Target={far})')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(args.out_dir, f'M4_asymmetry_FAR_{far}.pdf'))
        plt.savefig(os.path.join(args.out_dir, f'M4_asymmetry_FAR_{far}.png'))
        plt.close()

    # M5
    if df_b is not None:
        merged = pd.merge(df_a, df_b, on=['pair_id', 'snr', 'label', 'subset', 'modality'], suffixes=('_a', '_b'))
        m5_counts = []
        for far in far_targets:
            thr_a = p2_thr_a[far]
            thr_b = p2_thr_b[far]
            for snr in snr_order:
                df_m = merged[merged['snr'] == snr]
                if df_m.empty: continue
                
                pos = df_m[df_m['label'] == 1]
                neg = df_m[df_m['label'] == 0]
                
                # FR
                rescued_fr = pos[(pos['score_a'] < thr_a) & (pos['score_b'] >= thr_b)]
                broken_fr = pos[(pos['score_a'] >= thr_a) & (pos['score_b'] < thr_b)]
                
                # FA
                rescued_fa = neg[(neg['score_a'] >= thr_a) & (neg['score_b'] < thr_b)]
                broken_fa = neg[(neg['score_a'] < thr_a) & (neg['score_b'] >= thr_b)]
                
                m5_counts.append({
                    'FAR_Target': far, 'SNR': snr,
                    'Rescued_FR': len(rescued_fr), 'Broken_FR': len(broken_fr),
                    'Rescued_FA': len(rescued_fa), 'Broken_FA': len(broken_fa)
                })
                
                def write_ids(subset_df, name):
                    if not subset_df.empty:
                        with open(os.path.join(args.out_dir, f'M5_{name}_{snr}_FAR{far}.txt'), 'w') as f:
                            f.write('\n'.join(subset_df['pair_id'].astype(str).tolist()))
                            
                write_ids(rescued_fr, 'rescued_FR')
                write_ids(broken_fr, 'broken_FR')
                write_ids(rescued_fa, 'rescued_FA')
                write_ids(broken_fa, 'broken_FA')
                
        df_m5 = pd.DataFrame(m5_counts)
        df_m5.to_csv(os.path.join(args.out_dir, 'M5_rescue_counts.csv'), index=False)

    # M6
    if args.lmdb_dir:
        pair_ids = df_a['pair_id'].unique()
        kw_map = get_lmdb_keywords(args.lmdb_dir, pair_ids)
        
        if kw_map:
            for far in far_targets:
                thr = p2_thr_a[far]
                pos = df_a[df_a['label'] == 1].copy()
                pos['keyword'] = pos['pair_id'].map(kw_map)
                pos['rejected'] = pos['score'] < thr
                
                stats = pos.groupby('keyword').agg(
                    total=('pair_id', 'count'),
                    rejected=('rejected', 'sum'),
                ).reset_index()
                
                stats = stats[stats['total'] >= 10]
                stats['frr'] = stats['rejected'] / stats['total']
                stats['kw_len'] = stats['keyword'].apply(lambda x: len(x.split()))
                stats = stats.sort_values('frr', ascending=False)
                
                stats.to_csv(os.path.join(args.out_dir, f'M6_keyword_frr_FAR{far}.csv'), index=False)
                
                plt.figure(figsize=(10, 6))
                sns.scatterplot(data=stats, x='kw_len', y='frr', alpha=0.7)
                plt.title(f'Keyword Length vs FRR (P2, FAR={far})')
                plt.xlabel('Keyword Length (Phonemes)')
                plt.ylabel('FRR')
                plt.tight_layout()
                plt.savefig(os.path.join(args.out_dir, f'M6_scatter_FAR{far}.pdf'))
                plt.savefig(os.path.join(args.out_dir, f'M6_scatter_FAR{far}.png'))
                plt.close()
        else:
            print("M6: No keywords extracted, skipping M6.")
    else:
        print("M6: --lmdb_dir not provided, skipping M6.")
        
if __name__ == '__main__':
    main()
