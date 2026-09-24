import os
import sys
import argparse
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score, det_curve
from scipy.stats import pointbiserialr
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
import matplotlib.pyplot as plt

# Ensure imports work when run from repo root
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.error_analysis import compute_eer

def main():
    parser = argparse.ArgumentParser(description="H2: Analyze individual path reliability per SNR")
    parser.add_argument('--scores_csv', type=str, required=True, help="Path to the dumped CSV with path scores")
    parser.add_argument('--out_dir', type=str, required=True, help="Output directory for reports and plots")
    parser.add_argument('--subset', type=str, default=None, choices=['inset', 'outset'], help="Filter by subset")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    df = pd.read_csv(args.scores_csv)

    if args.subset:
        if args.subset == 'inset':
            df = df[df['subset'].str.contains('inset', case=False) | (df['subset'].str.contains('seen', case=False) & ~df['subset'].str.contains('unseen', case=False))].copy()
        elif args.subset == 'outset':
            df = df[df['subset'].str.contains('outset', case=False) | df['subset'].str.contains('unseen', case=False)].copy()
        
        if len(df) == 0:
            print(f"Error: No data found for subset {args.subset}.")
            sys.exit(1)

    # Convert SNR to a cleaner string or int
    def clean_snr(s):
        if isinstance(s, str) and 'clean' in s.lower():
            return 'clean'
        elif isinstance(s, str):
            return s.replace('dB', '').strip()
        return str(s)
    
    df['snr'] = df['snr'].apply(clean_snr)
    snrs = df['snr'].unique()
    
    paths = ['score_aa', 'score_ta', 'score_va', 'score_av', 'score_tv', 'score_vv']
    if not all(p in df.columns for p in paths):
        print(f"Error: Missing path scores in CSV. Columns found: {df.columns}")
        sys.exit(1)

    table1_data = []
    table2_data = []
    oracle_data = []

    for snr in snrs:
        df_snr = df[df['snr'] == snr].copy()
        y_true = df_snr['label'].values
        if len(np.unique(y_true)) < 2:
            continue
            
        # Table 1: AUC/EER per path
        # Table 2: Point-biserial correlation per path
        for p in paths:
            y_score = df_snr[p].values
            auc = roc_auc_score(y_true, y_score)
            eer = compute_eer(y_true, y_score)
            corr, pval = pointbiserialr(y_true, y_score)
            
            table1_data.append({'SNR': snr, 'Path': p, 'AUC': auc, 'EER': eer})
            table2_data.append({'SNR': snr, 'Path': p, 'Correlation': corr, 'p-value': pval})

        # Oracle bounds
        X = df_snr[paths].values
        clf = LogisticRegression() # Removed class_weight='balanced'
        
        # In-sample oracle (fit on eval, predict on eval)
        clf.fit(X, y_true)
        y_oracle_in = clf.predict_proba(X)[:, 1]
        oracle_auc_in = roc_auc_score(y_true, y_oracle_in)
        oracle_eer_in = compute_eer(y_true, y_oracle_in)
        
        # Cross-validated oracle
        y_oracle_cv = cross_val_predict(clf, X, y_true, cv=5, method='predict_proba')[:, 1]
        oracle_auc_cv = roc_auc_score(y_true, y_oracle_cv)
        oracle_eer_cv = compute_eer(y_true, y_oracle_cv)
        
        # Baseline fixed weight (the raw 'score' column in CSV)
        y_baseline = df_snr['score'].values
        base_auc = roc_auc_score(y_true, y_baseline)
        base_eer = compute_eer(y_true, y_baseline)
        
        oracle_data.append({
            'SNR': snr, 
            'Baseline_AUC': base_auc, 'Baseline_EER': base_eer,
            'Oracle_AUC_InSample': oracle_auc_in, 'Oracle_EER_InSample': oracle_eer_in,
            'Oracle_AUC_CV': oracle_auc_cv, 'Oracle_EER_CV': oracle_eer_cv,
            'CV_AUC_Gain': oracle_auc_cv - base_auc,
            'CV_EER_Reduction': base_eer - oracle_eer_cv
        })

    df_t1 = pd.DataFrame(table1_data)
    df_t2 = pd.DataFrame(table2_data)
    df_oracle = pd.DataFrame(oracle_data)

    # Plot 1: Path individual AUC vs SNR
    plt.figure(figsize=(10, 6))
    def sort_key(s):
        return 999 if s == 'clean' else int(s)
    
    sorted_snrs = sorted(snrs, key=sort_key, reverse=True)
    
    for p in paths:
        path_aucs = [df_t1[(df_t1['SNR'] == s) & (df_t1['Path'] == p)]['AUC'].values[0] for s in sorted_snrs if len(df_t1[(df_t1['SNR'] == s) & (df_t1['Path'] == p)]) > 0]
        # Only plot if we have data for all sorted snrs (or align them)
        valid_snrs = [s for s in sorted_snrs if len(df_t1[(df_t1['SNR'] == s) & (df_t1['Path'] == p)]) > 0]
        plt.plot(valid_snrs, path_aucs, marker='o', label=p)
        
    plt.title('Individual Path AUC vs SNR')
    plt.xlabel('SNR')
    plt.ylabel('AUC')
    plt.legend()
    plt.grid(True)
    plot_filename = 'path_auc_vs_snr.png'
    plot_path = os.path.join(args.out_dir, plot_filename)
    plt.savefig(plot_path)
    plt.close()

    # Save reports
    report_path = os.path.join(args.out_dir, 'H2_Path_Reliability_Report.md')
    with open(report_path, 'w') as f:
        subset_str = f" ({args.subset})" if args.subset else ""
        f.write(f"# H2: Path Reliability Analysis Report{subset_str}\n\n")
        
        f.write("## Table 1: Individual Path Performance (AUC/EER)\n")
        f.write(df_t1.to_markdown(index=False) + "\n\n")
        
        f.write("## Table 2: Point-Biserial Correlation (Score vs Label)\n")
        f.write(df_t2.to_markdown(index=False) + "\n\n")
        
        f.write("## Table 3: Oracle Upper Bound vs Fixed Weight Baseline\n")
        f.write("*Note: CV_AUC and CV_EER are computed using 5-fold cross-validation and represent realistic dynamic score fusion bounds.*\n\n")
        f.write(df_oracle.to_markdown(index=False) + "\n\n")
        
        f.write(f"![AUC Plot]({plot_filename})\n")

    print(f"H2 Analysis complete. Report saved to {report_path}")

if __name__ == '__main__':
    main()
