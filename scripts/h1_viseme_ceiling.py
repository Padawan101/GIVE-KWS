import os
import sys
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm

# Ensure imports work when run from repo root
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.fadata import PHONE_TO_VISEME, idx2p
from scripts.m7_overlap_audit import read_lmdb_phn_data, overlap_min
from scripts.error_analysis import find_threshold_by_far

discard_stats = {'total_phonemes': 0, 'discarded': 0}

def get_viseme_list(phn_idx_list):
    """Convert a list of phoneme indices or strings to viseme strings."""
    global discard_stats
    v_list = []
    for p in phn_idx_list:
        discard_stats['total_phonemes'] += 1
        
        if isinstance(p, (int, np.integer)):
            p_str = idx2p.get(int(p), '')
        else:
            p_str = str(p)
            
        p_str = p_str.upper().strip()
        v = PHONE_TO_VISEME.get(p_str, None)
        
        if not v:
            # Try removing stress markers (numbers)
            p_str_clean = ''.join([c for c in p_str if not c.isdigit()])
            v = PHONE_TO_VISEME.get(p_str_clean, None)
            
        if v:
            v_list.append(v)
        elif p_str not in ('<PAD>', 'SP', 'SPN', 'SIL', 'NOISE', ''):
            discard_stats['discarded'] += 1
    return v_list

def prepare_dataframe(csv_path, subset, lmdb_data):
    df = pd.read_csv(csv_path)
    
    def clean_snr(s):
        if isinstance(s, str) and 'clean' in s.lower():
            return 'clean'
        elif isinstance(s, str):
            return s.replace('dB', '').strip()
        return str(s)
    df['snr'] = df['snr'].apply(clean_snr)

    if subset:
        if subset == 'inset':
            df = df[df['subset'].str.contains('inset', case=False) | (df['subset'].str.contains('seen', case=False) & ~df['subset'].str.contains('unseen', case=False))].copy()
        elif subset == 'outset':
            df = df[df['subset'].str.contains('outset', case=False) | df['subset'].str.contains('unseen', case=False)].copy()
    
    overlap_p = []
    overlap_v = []
    collapse_vals = []

    for pid in df['pair_id']:
        if pid in lmdb_data:
            anc_p = lmdb_data[pid]['anc_phn_list']
            com_p = lmdb_data[pid]['com_phn_list']
            
            # Convert to visemes
            anc_v = get_viseme_list(anc_p)
            com_v = get_viseme_list(com_p)

            ov_p = overlap_min(anc_p, com_p)
            ov_v = overlap_min(anc_v, com_v)
            
            overlap_p.append(ov_p)
            overlap_v.append(ov_v)
            collapse_vals.append(ov_v - ov_p)
        else:
            overlap_p.append(np.nan)
            overlap_v.append(np.nan)
            collapse_vals.append(np.nan)

    df['overlap_phone'] = overlap_p
    df['overlap_viseme'] = overlap_v
    df['collapse'] = collapse_vals
    
    return df.dropna(subset=['collapse'])

def main():
    parser = argparse.ArgumentParser(description="H1: Viseme Ceiling Analysis")
    parser.add_argument('--scores_csv', type=str, required=True, help="Path to the dumped CSV with path scores")
    parser.add_argument('--scores_csv_audio_only', type=str, default=None, help="Path to the audio-only dumped CSV for H1-d comparison")
    parser.add_argument('--lmdb_unseen', type=str, required=True, help="Path to LMDB (must match the subset)")
    parser.add_argument('--out_dir', type=str, required=True, help="Output directory for reports and plots")
    parser.add_argument('--subset', type=str, default='outset', choices=['inset', 'outset'], help="Filter by subset (default: outset)")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    
    print("Loading LMDB phoneme data...")
    lmdb_data, _ = read_lmdb_phn_data(args.lmdb_unseen, progress_label=args.subset)
    
    print("Processing primary AV system data...")
    df = prepare_dataframe(args.scores_csv, args.subset, lmdb_data)
    if len(df) == 0:
        print("Error: No data found after processing primary CSV.")
        sys.exit(1)
        
    df_audio = None
    if args.scores_csv_audio_only:
        print("Processing Audio-only system data...")
        df_audio = prepare_dataframe(args.scores_csv_audio_only, args.subset, lmdb_data)
    
    # Calculate P2 fixed thresholds from 'clean' SNR
    far_target = 0.05
    df_clean = df[df['snr'] == 'clean']
    if len(df_clean) == 0:
        print("Error: Need 'clean' SNR in primary CSV to establish P2 threshold.")
        sys.exit(1)
    
    thresh_p2 = find_threshold_by_far(df_clean['label'].values, df_clean['score'].values, far_target)
    
    thresh_p2_audio = None
    if df_audio is not None:
        df_audio_clean = df_audio[df_audio['snr'] == 'clean']
        if len(df_audio_clean) > 0:
            thresh_p2_audio = find_threshold_by_far(df_audio_clean['label'].values, df_audio_clean['score'].values, far_target)
    
    snrs = df['snr'].unique()
    
    # Assert discard rate < 5%
    discard_rate = discard_stats['discarded'] / max(1, discard_stats['total_phonemes'])
    if discard_rate > 0.05:
        raise ValueError(f"CRITICAL ERROR: Viseme discard rate is {discard_rate*100:.2f}%, which is > 5%. "
                         f"Check phoneme format mismatch between LMDB and PHONE_TO_VISEME. "
                         f"Stats: {discard_stats}")
    
    # H1-a: Negative samples collapse distribution
    df_neg = df[df['label'] == 0].copy()
    plt.figure(figsize=(8, 5))
    plt.hist(df_neg['collapse'], bins=20, alpha=0.7, color='blue', edgecolor='black')
    plt.title('H1-a: Collapse Distribution (Negative Pairs)')
    plt.xlabel('Collapse (Viseme Overlap - Phone Overlap)')
    plt.ylabel('Frequency')
    plt.grid(axis='y')
    plt.savefig(os.path.join(args.out_dir, 'H1a_collapse_hist.png'))
    plt.close()

    # Create collapse bins for plotting
    bins = [-0.1, 0.05, 0.15, 0.25, 0.35, 1.0]
    labels = ['~0', '0.1', '0.2', '0.3', '>0.4']
    df_neg['collapse_bin'] = pd.cut(df_neg['collapse'], bins=bins, labels=labels)
    
    # P0-1: 2D Binning (Control for overlap_phone)
    p_bins = [-0.1, 0.33, 0.66, 1.0]
    p_labels = ['Low Phone Ov', 'Med Phone Ov', 'High Phone Ov']
    df_neg['phone_bin'] = pd.cut(df_neg['overlap_phone'], bins=p_bins, labels=p_labels)
    df_neg['is_fa'] = (df_neg['score'] >= thresh_p2).astype(int)
    
    plt.figure(figsize=(10, 6))
    for p_label in p_labels:
        df_sub = df_neg[df_neg['phone_bin'] == p_label]
        if len(df_sub) == 0: continue
        far_by_bin = df_sub.groupby('collapse_bin', observed=False)['is_fa'].mean()
        plt.plot(labels, far_by_bin.values * 100, marker='o', label=p_label)
        
    plt.title(f'P0-1: FAR vs Collapse controlling for Phone Overlap (P2 Thr)')
    plt.xlabel('Collapse Bin')
    plt.ylabel('False Alarm Rate (%)')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(args.out_dir, 'H1_2D_binning.png'))
    plt.close()

    # P0-1: Logistic Regression Check
    X = df_neg[['overlap_phone', 'collapse']].values
    X = sm.add_constant(X)
    y = df_neg['is_fa'].values
    log_reg = sm.Logit(y, X)
    try:
        lr_result = log_reg.fit(disp=0)
        lr_summary = lr_result.summary().as_text()
    except Exception as e:
        lr_summary = f"Logistic Regression failed: {e}"

    # H1-d: Audio-only vs AV comparison
    if df_audio is not None and thresh_p2_audio is not None:
        df_audio_neg = df_audio[df_audio['label'] == 0].copy()
        df_audio_neg['is_fa'] = (df_audio_neg['score'] >= thresh_p2_audio).astype(int)
        df_audio_neg['collapse_bin'] = pd.cut(df_audio_neg['collapse'], bins=bins, labels=labels)
        
        # Only plot for -10dB to make it clear
        df_neg_10 = df_neg[df_neg['snr'] == '-10']
        df_audio_neg_10 = df_audio_neg[df_audio_neg['snr'] == '-10']
        
        far_av = df_neg_10.groupby('collapse_bin', observed=False)['is_fa'].mean()
        far_ao = df_audio_neg_10.groupby('collapse_bin', observed=False)['is_fa'].mean()
        
        plt.figure(figsize=(10, 6))
        plt.plot(labels, far_av.values * 100, marker='o', label='AV System (-10dB)')
        plt.plot(labels, far_ao.values * 100, marker='s', linestyle='--', label='Audio-only System (-10dB)')
        plt.title('H1-d: FAR vs Collapse (AV vs Audio-only at -10dB)')
        plt.xlabel('Collapse Bin')
        plt.ylabel('False Alarm Rate (%)')
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(args.out_dir, 'H1d_av_vs_audio.png'))
        plt.close()

    # H1-e: Top 20 collapse word pairs causing false alarms at -10dB
    df_m10 = df_neg[df_neg['snr'] == '-10'].copy()
    if len(df_m10) > 0:
        df_fa = df_m10[df_m10['is_fa'] == 1].copy()
        top_fa = df_fa.sort_values(by='collapse', ascending=False).head(20)
    else:
        top_fa = pd.DataFrame()

    report_path = os.path.join(args.out_dir, 'H1_Viseme_Ceiling_Report.md')
    with open(report_path, 'w') as f:
        f.write("# H1: Viseme Ceiling Analysis Report\n\n")
        f.write(f"Subset: **{args.subset}**\n")
        
        discard_rate = discard_stats['discarded'] / max(1, discard_stats['total_phonemes'])
        f.write(f"Viseme mapping discarded {discard_stats['discarded']}/{discard_stats['total_phonemes']} ({discard_rate*100:.2f}%) phonemes.\n\n")
        
        f.write("## Logistic Regression (FAR ~ Phone_Overlap + Collapse)\n")
        f.write("```\n")
        f.write(lr_summary + "\n")
        f.write("```\n\n")
        
        f.write("## Generated Plots\n")
        f.write("1. `H1a_collapse_hist.png`: Overall distribution of collapse values.\n")
        f.write("2. `H1_2D_binning.png`: FAR vs Collapse, stratified by Phone Overlap (P0-1 Fix).\n")
        if df_audio is not None:
            f.write("3. `H1d_av_vs_audio.png`: AV vs Audio-only FAR across collapse bins (P0-2 Fix).\n")
        f.write("\n")
        
        f.write("## Top 20 False Alarms at -10dB by Collapse\n")
        if len(top_fa) > 0:
            cols = ['pair_id', 'score', 'overlap_phone', 'overlap_viseme', 'collapse']
            f.write(top_fa[cols].to_markdown(index=False))
        else:
            f.write("No -10dB data available for top 20.")
            
    print(f"H1 Analysis complete. Report saved to {report_path}")

if __name__ == '__main__':
    main()
