#!/usr/bin/env python3
import os
import sys
import time
import msgpack
import msgpack_numpy
import lmdb
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import mannwhitneyu

msgpack_numpy.patch()

def read_lmdb_phn_data(lmdb_path, expected_unique=None, progress_label=""):
    env = lmdb.open(lmdb_path, readonly=True, lock=False,
                    readahead=True, meminit=False, subdir=True)
                    
    unique_kws = set()
    pair_weighted_lengths = []
    
    with env.begin(buffers=True) as txn:
        keys_raw = txn.get(b"__keys__")
        if keys_raw is None:
            print(f"  [!] __keys__ not found in {lmdb_path}")
            env.close()
            return [], []
            
        keys = msgpack.unpackb(bytes(keys_raw), raw=False, strict_map_key=False)
        total = len(keys)
        print(f"  [{progress_label}] Reading {total} pairs from {os.path.basename(lmdb_path)} ...")
        
        for k in keys:
            raw = txn.get(k.encode("ascii"))
            if raw is None: continue
            fd = msgpack.unpackb(bytes(raw), raw=False, strict_map_key=False)
            
            anc_phn = fd.get("anc_phn_list", None)
            com_phn = fd.get("com_phn_list", None)
            
            def get_identity(phn_list):
                if phn_list is None: return None
                if hasattr(phn_list, "tolist"): phn_list = phn_list.tolist()
                return tuple(p for p in phn_list if p != 0)

            def get_length(phn_list):
                if phn_list is None: return 0
                if hasattr(phn_list, "tolist"): phn_list = phn_list.tolist()
                return len([p for p in phn_list if p not in (0, 71)])
                
            id_anc = get_identity(anc_phn)
            id_com = get_identity(com_phn)
            len_anc = get_length(anc_phn)
            len_com = get_length(com_phn)
            
            if id_anc is not None and len_anc > 0:
                unique_kws.add(id_anc)
                pair_weighted_lengths.append(len_anc)
                
            if id_com is not None and len_com > 0:
                unique_kws.add(id_com)
                pair_weighted_lengths.append(len_com)
                
    env.close()
    
    actual_unique = len(unique_kws)
    print(f"  [{progress_label}] Extracted {actual_unique} unique keywords.")
    
    if expected_unique is not None:
        if actual_unique != expected_unique:
            print(f"  [!] WARNING: Expected {expected_unique} unique keywords for {progress_label}, but found {actual_unique}.")
            print(f"      (This might be due to collecting both anc and com, or spaces merging different keywords.)")
        
    unique_lengths = [len(kw) for kw in unique_kws]
    
    return unique_lengths, pair_weighted_lengths

def print_stats(name, data):
    print(f"\n--- {name} Statistics ---")
    data_series = pd.Series(data)
    print(data_series.describe())
    print(f"Median: {np.median(data)}")

def main():
    lmdb_seen = "./local_data/lmdb_lip_roi/features_eval_seen"
    lmdb_unseen = "./local_data/lmdb_lip_roi/features_eval_unseen"
    out_dir = "./results/H2_keyword_length"
    os.makedirs(out_dir, exist_ok=True)
    
    print("Checking p2idx from fadata to confirm padding/silence logic...")
    print("According to fadata.py: index 0 is '<pad>', index 71 is ' ' (space).")
    
    seen_unique_len, seen_pair_len = read_lmdb_phn_data(lmdb_seen, expected_unique=2174, progress_label="Eval-seen")
    unseen_unique_len, unseen_pair_len = read_lmdb_phn_data(lmdb_unseen, expected_unique=1445, progress_label="Eval-unseen")
    
    # Statistical Test (Mann-Whitney U) on Pair-Weighted lengths
    stat, p_value = mannwhitneyu(seen_pair_len, unseen_pair_len, alternative='less')
    
    print("\n=======================================================")
    print("Statistical Analysis (Pair-Weighted Keyword Lengths)")
    print("=======================================================")
    print(f"Mann-Whitney U Test: statistic={stat}, p-value={p_value:e}")
    if p_value < 0.05:
        print("Result: Eval-seen keyword lengths are SIGNIFICANTLY SHORTER than Eval-unseen (p < 0.05).")
    else:
        print("Result: No significant difference found.")
    
    # Print numerical stats
    print_stats("Eval-seen (Pair-Weighted)", seen_pair_len)
    print_stats("Eval-unseen (Pair-Weighted)", unseen_pair_len)
    
    # Plotting Pair-Weighted Distribution
    df_seen_pair = pd.DataFrame({'Length': seen_pair_len, 'Subset': 'Eval-seen (Inset)'})
    df_unseen_pair = pd.DataFrame({'Length': unseen_pair_len, 'Subset': 'Eval-blind (Outset)'})
    df_pair = pd.concat([df_seen_pair, df_unseen_pair], ignore_index=True)
    
    plt.figure(figsize=(10, 6))
    sns.histplot(data=df_pair, x='Length', hue='Subset', bins=range(1, 20),
                 discrete=True, stat='probability', common_norm=False, 
                 palette={'Eval-seen (Inset)': 'blue', 'Eval-blind (Outset)': 'orange'}, alpha=0.5)
    plt.title('Pair-Weighted Keyword Phoneme Length Distribution')
    plt.xlabel('Number of Phonemes (excluding <pad> and space)')
    plt.ylabel('Proportion')
    plt.xticks(range(1, 20))
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    # Add medians
    median_seen = np.median(seen_pair_len)
    median_unseen = np.median(unseen_pair_len)
    plt.axvline(median_seen, color='blue', linestyle='dashed', linewidth=2, label=f'Median Seen: {median_seen}')
    plt.axvline(median_unseen, color='orange', linestyle='dashed', linewidth=2, label=f'Median Blind: {median_unseen}')
    plt.legend()
    
    out_path = os.path.join(out_dir, 'keyword_length_pair_weighted.png')
    plt.savefig(out_path, dpi=300)
    print(f"\nPlot saved to {out_path}")
    
    df_pair.to_csv(os.path.join(out_dir, 'keyword_lengths_pair_weighted.csv'), index=False)

if __name__ == '__main__':
    main()
