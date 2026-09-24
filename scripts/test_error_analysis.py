import os
import pandas as pd
import numpy as np
import subprocess
import shutil

def create_mock_data(n_samples=1000):
    np.random.seed(42)
    # Generate scores where System B is slightly better than System A
    labels = np.random.randint(0, 2, n_samples)
    scores_a = np.random.normal(loc=labels, scale=1.0)
    scores_b = np.random.normal(loc=labels*1.2, scale=0.8) # B has better separation
    
    snrs = np.random.choice(['clean', '5', '0', '-5', '-10'], n_samples)
    
    df_a = pd.DataFrame({
        'pair_id': [f'pair_{i}' for i in range(n_samples)],
        'label': labels,
        'snr': snrs,
        'subset': ['outset'] * n_samples,
        'modality': ['tva_va'] * n_samples,
        'score': scores_a
    })
    
    df_b = pd.DataFrame({
        'pair_id': [f'pair_{i}' for i in range(n_samples)],
        'label': labels,
        'snr': snrs,
        'subset': ['outset'] * n_samples,
        'modality': ['tva_va'] * n_samples,
        'score': scores_b
    })
    
    return df_a, df_b

def run_test():
    out_dir = "test_error_analysis_out"
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
        
    df_a, df_b = create_mock_data(2000)
    df_a.to_csv("mock_scores_a.csv", index=False)
    df_b.to_csv("mock_scores_b.csv", index=False)
    
    cmd = [
        "python3", "scripts/error_analysis.py",
        "--scores_a", "mock_scores_a.csv",
        "--scores_b", "mock_scores_b.csv",
        "--out_dir", out_dir,
        "--n_bootstrap", "100" # fast test
    ]
    
    print("Running error_analysis.py with mock data...")
    res = subprocess.run(cmd, capture_output=True, text=True)
    
    print(res.stdout)
    if res.returncode != 0:
        print("Error occurred!")
        print(res.stderr)
        return False
        
    # Check outputs
    expected_files = [
        "M3_operating_points.csv",
        "M3_operating_points.md",
        "M4_asymmetry_FAR_0.01.pdf",
        "M4_asymmetry_FAR_0.01.png",
        "M5_rescue_counts.csv"
    ]
    
    for f in expected_files:
        if not os.path.exists(os.path.join(out_dir, f)):
            print(f"Missing expected output: {f}")
            return False
            
    print("All tests passed successfully.")
    
    # Cleanup
    os.remove("mock_scores_a.csv")
    os.remove("mock_scores_b.csv")
    shutil.rmtree(out_dir)
    return True

if __name__ == "__main__":
    run_test()
