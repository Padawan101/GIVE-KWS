#!/usr/bin/env python3
"""
B.6 機制量測腳本 — 投影空間還原距離

載入 checkpoint，對 eval 樣本各 SNR 前向至 128 維投影空間，計算：
  cos(proj(GCA(noisy)), proj(clean))   vs   cos(proj(noisy), proj(clean))

「投影空間距離縮小而原始 MSE 不動」→ 判別子空間還原的機制證據。

產出：
  - B6_summary.csv       : 每 SNR 的平均 cosine/MSE 統計
  - B6_summary.md        : Markdown 格式表格
  - B6_per_snr_cosine.pdf/.png : 柱狀圖
"""

import os
import sys
import argparse
import logging
import csv

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

# === Add project root to path ===
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, PROJECT_ROOT)

from model.tva_model import TVA_KWS_PLCL_AVmask


def load_model(args, ckpt_path):
    """Initialise model and load checkpoint weights."""
    torch.manual_seed(args.net_init_seed)
    torch.cuda.manual_seed_all(args.net_init_seed)
    np.random.seed(args.seed)
    import random
    random.seed(args.seed)
    torch.backends.cudnn.deterministic = True

    model = TVA_KWS_PLCL_AVmask(args=args).cuda()
    state_dict = torch.load(ckpt_path, map_location='cpu')
    match = model.load_state_dict(state_dict['state_dict'], strict=False)
    logging.info(f"Loaded {ckpt_path}: {match}")
    model.eval()
    return model


def project_audio(model, raw_384, mask):
    """
    Apply Audi_QryProj + mm_adapter to 384-d audio features → 128-d projection.
    
    Parameters
    ----------
    model : TVA_KWS_PLCL_AVmask
    raw_384 : [B, T, 384]  audio features (noisy, GCA'd, or clean)
    mask    : [B, T, 1]    valid-frame mask

    Returns
    -------
    proj_128 : [B, T, 128]  projected features (padding zeroed)
    """
    masked = raw_384 * mask
    proj = model.Audi_QryProj(masked)      # [B, T, 128]
    proj = model.mm_adapter(proj)           # [B, T, 128]
    proj = proj * mask                      # zero padding
    return proj


def cosine_per_sample(a, b, mask):
    """
    Mean cosine similarity across valid frames, per sample.

    Parameters
    ----------
    a, b : [B, T, D]
    mask : [B, T, 1]

    Returns
    -------
    cos_mean : [B]   mean cosine over valid frames for each sample
    """
    # Per-frame cosine: [B, T]
    cos = F.cosine_similarity(a, b, dim=-1, eps=1e-8)  # [B, T]
    valid = mask.squeeze(-1)  # [B, T]
    # Mask and average
    cos_masked = cos * valid
    n_valid = valid.sum(dim=1).clamp(min=1e-8)
    return cos_masked.sum(dim=1) / n_valid


def mse_per_sample(a, b, mask):
    """
    Mean MSE across valid frames, per sample.

    Parameters
    ----------
    a, b : [B, T, D]
    mask : [B, T, 1]

    Returns
    -------
    mse_mean : [B]  mean MSE per sample
    """
    diff_sq = (a - b) ** 2  # [B, T, D]
    # Mean over feature dim → [B, T]
    diff_sq_frame = diff_sq.mean(dim=-1)
    valid = mask.squeeze(-1)
    diff_masked = diff_sq_frame * valid
    n_valid = valid.sum(dim=1).clamp(min=1e-8)
    return diff_masked.sum(dim=1) / n_valid


def run_measurement(model, dataloader, snr_label, video_ablation_mode='none'):
    """
    For every batch, compute:
      1. raw_384:   noisy com_audi_fea (before GCA)
      2. gca_384:   com_audi_fea after FlamingoGCA
      3. clean_384: clean_com_audi_fea
    Then project each into 128-d and compute cosine + MSE.

    Returns dict of accumulated statistics.
    """
    stats = {
        # Raw 384-d space
        'raw384_cos_clean': [],   # cos(noisy_384, clean_384)
        'raw384_mse_clean': [],   # MSE(noisy_384, clean_384)
        # After GCA, still 384-d
        'gca384_cos_clean': [],   # cos(GCA(noisy)_384, clean_384)
        'gca384_mse_clean': [],   # MSE(GCA(noisy)_384, clean_384)
        # Projected 128-d space
        'proj_noisy_cos_clean': [],  # cos(proj(noisy), proj(clean))
        'proj_gca_cos_clean': [],    # cos(proj(GCA(noisy)), proj(clean))
        'proj_noisy_mse_clean': [],  # MSE(proj(noisy), proj(clean))
        'proj_gca_mse_clean': [],    # MSE(proj(GCA(noisy)), proj(clean))
        # GCA gate values
        'alpha_attn': [],
        'alpha_ffw': [],
    }

    with torch.no_grad():
        for data, meta, fa_path in tqdm(dataloader, desc=f"Measuring {snr_label}", ncols=100, leave=False):
            for key in data:
                data[key] = data[key].cuda()

            mask = data['com_audi_mask']  # [B, T, 1]

            # === Step 1: Capture raw noisy audio ===
            raw_noisy = data['com_audi_fea'] * mask  # [B, T, 384]

            # === Step 2: Get clean audio ===
            clean_384 = data['clean_com_audi_fea'] * mask  # [B, T, 384]

            # === Step 3: Run GCA on noisy ===
            com_vide_fea = data['com_vide_fea']
            com_vide_mask = data['com_vide_mask']

            if hasattr(model, 'flamingo_gca') and video_ablation_mode != 'drop':
                gca_out = model.flamingo_gca(
                    raw_noisy, com_vide_fea,
                    mask, com_vide_mask,
                    local_gate=None,
                )
            else:
                # Non-flamingo or drop mode: GCA is identity
                gca_out = raw_noisy

            # === Step 4: Compute raw 384-d metrics ===
            stats['raw384_cos_clean'].append(cosine_per_sample(raw_noisy, clean_384, mask).cpu())
            stats['raw384_mse_clean'].append(mse_per_sample(raw_noisy, clean_384, mask).cpu())
            stats['gca384_cos_clean'].append(cosine_per_sample(gca_out, clean_384, mask).cpu())
            stats['gca384_mse_clean'].append(mse_per_sample(gca_out, clean_384, mask).cpu())

            # === Step 5: Project to 128-d ===
            proj_noisy = project_audio(model, raw_noisy, mask)
            proj_gca   = project_audio(model, gca_out, mask)
            proj_clean = project_audio(model, clean_384, mask)

            stats['proj_noisy_cos_clean'].append(cosine_per_sample(proj_noisy, proj_clean, mask).cpu())
            stats['proj_gca_cos_clean'].append(cosine_per_sample(proj_gca, proj_clean, mask).cpu())
            stats['proj_noisy_mse_clean'].append(mse_per_sample(proj_noisy, proj_clean, mask).cpu())
            stats['proj_gca_mse_clean'].append(mse_per_sample(proj_gca, proj_clean, mask).cpu())

            # === Gate values ===
            if hasattr(model, 'flamingo_gca'):
                gv = model.flamingo_gca.get_gate_values()
                stats['alpha_attn'].append(gv.get('tanh_alpha_attn', 0.0))
                stats['alpha_ffw'].append(gv.get('tanh_alpha_ffw', 0.0))

    # Aggregate: concat all per-sample tensors, then mean
    result = {}
    for key in stats:
        if key in ('alpha_attn', 'alpha_ffw'):
            result[key] = np.mean(stats[key]) if stats[key] else 0.0
        else:
            all_vals = torch.cat(stats[key], dim=0)
            result[f'{key}_mean'] = all_vals.mean().item()
            result[f'{key}_std']  = all_vals.std().item()

    return result


def make_plots(results_by_snr, out_dir):
    """Generate bar chart comparing cos(proj(noisy), proj(clean)) vs cos(proj(GCA), proj(clean)) per SNR."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    snrs = list(results_by_snr.keys())
    cos_noisy = [results_by_snr[s]['proj_noisy_cos_clean_mean'] for s in snrs]
    cos_gca   = [results_by_snr[s]['proj_gca_cos_clean_mean'] for s in snrs]
    cos_noisy_std = [results_by_snr[s]['proj_noisy_cos_clean_std'] for s in snrs]
    cos_gca_std   = [results_by_snr[s]['proj_gca_cos_clean_std'] for s in snrs]

    x = np.arange(len(snrs))
    width = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # --- Plot 1: 128-d projected cosine ---
    ax = axes[0]
    bars1 = ax.bar(x - width/2, cos_noisy, width, yerr=cos_noisy_std,
                   label='proj(noisy) vs proj(clean)', color='#e74c3c', alpha=0.85, capsize=4)
    bars2 = ax.bar(x + width/2, cos_gca, width, yerr=cos_gca_std,
                   label='proj(GCA(noisy)) vs proj(clean)', color='#2ecc71', alpha=0.85, capsize=4)
    ax.set_xlabel('SNR')
    ax.set_ylabel('Cosine Similarity (128-d projection)')
    ax.set_title('B.6: Projection Space Restoration')
    ax.set_xticks(x)
    ax.set_xticklabels(snrs)
    ax.legend(fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.grid(axis='y', alpha=0.3)

    # --- Plot 2: 384-d raw cosine ---
    cos_raw_noisy = [results_by_snr[s]['raw384_cos_clean_mean'] for s in snrs]
    cos_raw_gca   = [results_by_snr[s]['gca384_cos_clean_mean'] for s in snrs]
    cos_raw_noisy_std = [results_by_snr[s]['raw384_cos_clean_std'] for s in snrs]
    cos_raw_gca_std   = [results_by_snr[s]['gca384_cos_clean_std'] for s in snrs]

    ax2 = axes[1]
    ax2.bar(x - width/2, cos_raw_noisy, width, yerr=cos_raw_noisy_std,
            label='noisy_384 vs clean_384', color='#e74c3c', alpha=0.85, capsize=4)
    ax2.bar(x + width/2, cos_raw_gca, width, yerr=cos_raw_gca_std,
            label='GCA(noisy)_384 vs clean_384', color='#2ecc71', alpha=0.85, capsize=4)
    ax2.set_xlabel('SNR')
    ax2.set_ylabel('Cosine Similarity (384-d raw)')
    ax2.set_title('B.6: Raw Feature Space')
    ax2.set_xticks(x)
    ax2.set_xticklabels(snrs)
    ax2.legend(fontsize=8)
    ax2.set_ylim(0, 1.05)
    ax2.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(out_dir, f'B6_per_snr_cosine.{ext}'), dpi=200, bbox_inches='tight')
    plt.close(fig)
    logging.info(f"Saved plots to {out_dir}/B6_per_snr_cosine.pdf/.png")

    # --- Plot 3: Delta chart (how much GCA improves cosine) ---
    fig2, ax3 = plt.subplots(figsize=(8, 5))
    delta_proj = [cos_gca[i] - cos_noisy[i] for i in range(len(snrs))]
    delta_raw  = [cos_raw_gca[i] - cos_raw_noisy[i] for i in range(len(snrs))]

    ax3.bar(x - width/2, delta_raw, width, label='Δcos (384-d raw)', color='#3498db', alpha=0.85)
    ax3.bar(x + width/2, delta_proj, width, label='Δcos (128-d proj)', color='#9b59b6', alpha=0.85)
    ax3.set_xlabel('SNR')
    ax3.set_ylabel('Δ Cosine (GCA - noisy)')
    ax3.set_title('B.6: GCA Improvement in Cosine Similarity')
    ax3.set_xticks(x)
    ax3.set_xticklabels(snrs)
    ax3.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    ax3.legend(fontsize=9)
    ax3.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    for ext in ('pdf', 'png'):
        fig2.savefig(os.path.join(out_dir, f'B6_delta_cosine.{ext}'), dpi=200, bbox_inches='tight')
    plt.close(fig2)
    logging.info(f"Saved delta plots to {out_dir}/B6_delta_cosine.pdf/.png")


def main():
    parser = argparse.ArgumentParser(description='B.6 Mechanism Measurement: Projection Distance')

    # Data args (mirror test.py)
    parser.add_argument('--test_snrs',     type=str,   default='5,0,-5,-10')
    parser.add_argument('--eval_csv',      type=str,   default='eval_seen,eval_unseen')
    parser.add_argument('--datalist_dir',  type=str,   default='./local_data/dataset_list')
    parser.add_argument('--prob_addNoise', type=float, default=1.0)
    parser.add_argument('--batch_size',    type=int,   default=128)
    parser.add_argument('--network',       type=str,   default='TVA_KWS_PLCL_AVmask')
    parser.add_argument('--seed',          type=int,   default=27863875)
    parser.add_argument('--net_init_seed', type=int,   default=27863875)
    parser.add_argument('--out_dir',       type=str,   default='./results/B6_measure')
    parser.add_argument('--model_path',    type=str,   required=True)
    parser.add_argument('--bgn_epoch',     type=int,   default=2)
    parser.add_argument('--end_epoch',     type=int,   default=2)
    parser.add_argument('--maxlen_text',   type=int,   default=40)
    parser.add_argument('--maxlen_vide',   type=int,   default=50)
    parser.add_argument('--maxlen_audi',   type=int,   default=100)

    # LMDB
    parser.add_argument('--use_lmdb', action='store_true')
    parser.add_argument('--lmdb_dir', type=str, default='./local_data/lmdb')
    parser.add_argument('--num_workers', type=int, default=8)

    # Model architecture args
    parser.add_argument('--vgm_mode', type=str, default='flamingo',
                        choices=['original', 'fixed', 'flamingo'])
    parser.add_argument('--gca_fusion', type=str, default='convex',
                        choices=['additive', 'convex'])
    parser.add_argument('--gca_layers', type=int, default=1)
    parser.add_argument('--gca_heads', type=int, default=6)
    parser.add_argument('--gca_ffw_ratio', type=int, default=4)
    parser.add_argument('--vgm_local_gate', action='store_true')
    parser.add_argument('--lambda_router', type=float, default=1.0)

    parser.add_argument('--video_encoder', type=str, default='avhubert',
                        choices=['cnn_resnet', 'avhubert', 'avhubert_base'])
    parser.add_argument('--avhubert_lmdb_dir', type=str, default='./local_data/lmdb_avhubert')

    # Subset selection
    parser.add_argument('--subset', type=str, default='outset',
                        choices=['inset', 'outset'],
                        help='Which eval subset to measure (default: outset)')

    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format='[%(asctime)s] %(message)s',
        datefmt='%H:%M:%S',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(os.path.join(args.out_dir, 'B6_measure.log')),
        ]
    )

    # Parse SNRs
    test_snr_list = [int(x) for x in args.test_snrs.split(',')]

    # Setup data loaders (LMDB only)
    assert getattr(args, 'use_lmdb', False), "B.6 measurement requires --use_lmdb"
    from loader.dataloader_lmdb import get_test_dataloader_lmdb
    import multiprocessing as std_mp
    shared_snr = std_mp.get_context("spawn").Value('i', -32768)

    subset_name = 'eval_unseen' if args.subset == 'outset' else 'eval_seen'
    data_loader = get_test_dataloader_lmdb(args, subset_name, shared_snr=shared_snr)

    snr_modes = ['clean'] + test_snr_list
    logging.info(f"SNR modes to measure: {snr_modes}")

    # Iterate epochs
    for epoch in range(args.bgn_epoch, args.end_epoch + 1):
        ckpt_path = os.path.join(args.model_path, f'epoch{epoch}.pth')
        if not os.path.exists(ckpt_path):
            logging.warning(f"Checkpoint not found: {ckpt_path}, skipping")
            continue

        model = load_model(args, ckpt_path)
        logging.info(f"=== Epoch {epoch} ===")

        # Report gate values
        if hasattr(model, 'flamingo_gca'):
            gv = model.flamingo_gca.get_gate_values()
            logging.info(f"  Gate values: {gv}")

        results_by_snr = {}

        for mode in snr_modes:
            snr_label = 'clean' if mode == 'clean' else f'{mode}dB'

            # Set shared SNR for dataloader
            with shared_snr.get_lock():
                shared_snr.value = -32768 if mode == 'clean' else int(mode)

            result = run_measurement(model, data_loader, snr_label)
            results_by_snr[snr_label] = result

            logging.info(f"  [{snr_label}]")
            logging.info(f"    384-d raw:  cos(noisy,clean)={result['raw384_cos_clean_mean']:.4f}±{result['raw384_cos_clean_std']:.4f}"
                         f"  MSE={result['raw384_mse_clean_mean']:.4f}")
            logging.info(f"    384-d GCA:  cos(GCA,clean)  ={result['gca384_cos_clean_mean']:.4f}±{result['gca384_cos_clean_std']:.4f}"
                         f"  MSE={result['gca384_mse_clean_mean']:.4f}")
            logging.info(f"    128-d proj: cos(noisy,clean)={result['proj_noisy_cos_clean_mean']:.4f}±{result['proj_noisy_cos_clean_std']:.4f}"
                         f"  MSE={result['proj_noisy_mse_clean_mean']:.4f}")
            logging.info(f"    128-d proj: cos(GCA,clean)  ={result['proj_gca_cos_clean_mean']:.4f}±{result['proj_gca_cos_clean_std']:.4f}"
                         f"  MSE={result['proj_gca_mse_clean_mean']:.4f}")
            delta_proj = result['proj_gca_cos_clean_mean'] - result['proj_noisy_cos_clean_mean']
            delta_raw  = result['gca384_cos_clean_mean'] - result['raw384_cos_clean_mean']
            logging.info(f"    Δcos: 384-d={delta_raw:+.4f}  128-d={delta_proj:+.4f}")

        # === Write CSV ===
        csv_path = os.path.join(args.out_dir, f'B6_summary_epoch{epoch}.csv')
        fieldnames = ['snr',
                      'raw384_cos_mean', 'raw384_cos_std', 'raw384_mse_mean',
                      'gca384_cos_mean', 'gca384_cos_std', 'gca384_mse_mean',
                      'proj_noisy_cos_mean', 'proj_noisy_cos_std', 'proj_noisy_mse_mean',
                      'proj_gca_cos_mean', 'proj_gca_cos_std', 'proj_gca_mse_mean',
                      'delta_cos_384', 'delta_cos_128',
                      'alpha_attn', 'alpha_ffw']

        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for snr_label, r in results_by_snr.items():
                writer.writerow({
                    'snr': snr_label,
                    'raw384_cos_mean':       round(r['raw384_cos_clean_mean'], 4),
                    'raw384_cos_std':        round(r['raw384_cos_clean_std'], 4),
                    'raw384_mse_mean':       round(r['raw384_mse_clean_mean'], 4),
                    'gca384_cos_mean':       round(r['gca384_cos_clean_mean'], 4),
                    'gca384_cos_std':        round(r['gca384_cos_clean_std'], 4),
                    'gca384_mse_mean':       round(r['gca384_mse_clean_mean'], 4),
                    'proj_noisy_cos_mean':   round(r['proj_noisy_cos_clean_mean'], 4),
                    'proj_noisy_cos_std':    round(r['proj_noisy_cos_clean_std'], 4),
                    'proj_noisy_mse_mean':   round(r['proj_noisy_mse_clean_mean'], 4),
                    'proj_gca_cos_mean':     round(r['proj_gca_cos_clean_mean'], 4),
                    'proj_gca_cos_std':      round(r['proj_gca_cos_clean_std'], 4),
                    'proj_gca_mse_mean':     round(r['proj_gca_mse_clean_mean'], 4),
                    'delta_cos_384':         round(r['gca384_cos_clean_mean'] - r['raw384_cos_clean_mean'], 4),
                    'delta_cos_128':         round(r['proj_gca_cos_clean_mean'] - r['proj_noisy_cos_clean_mean'], 4),
                    'alpha_attn':            round(r.get('alpha_attn', 0.0), 4),
                    'alpha_ffw':             round(r.get('alpha_ffw', 0.0), 4),
                })
        logging.info(f"Saved CSV: {csv_path}")

        # === Write Markdown summary ===
        md_path = os.path.join(args.out_dir, f'B6_summary_epoch{epoch}.md')
        with open(md_path, 'w', encoding='utf-8') as f:
            f.write(f"# B.6 Projection Distance Measurement (Epoch {epoch})\n\n")
            if hasattr(model, 'flamingo_gca'):
                gv = model.flamingo_gca.get_gate_values()
                f.write(f"**Gate values**: tanh(α_attn)={gv.get('tanh_alpha_attn', 0):.4f}, "
                        f"tanh(α_ffw)={gv.get('tanh_alpha_ffw', 0):.4f}\n\n")

            f.write("## 384-d Raw Feature Space\n\n")
            f.write("| SNR | cos(noisy,clean) | cos(GCA,clean) | Δcos | MSE(noisy) | MSE(GCA) |\n")
            f.write("|-----|-----------------|----------------|------|------------|----------|\n")
            for snr_label, r in results_by_snr.items():
                delta = r['gca384_cos_clean_mean'] - r['raw384_cos_clean_mean']
                f.write(f"| {snr_label} "
                        f"| {r['raw384_cos_clean_mean']:.4f}±{r['raw384_cos_clean_std']:.4f} "
                        f"| {r['gca384_cos_clean_mean']:.4f}±{r['gca384_cos_clean_std']:.4f} "
                        f"| {delta:+.4f} "
                        f"| {r['raw384_mse_clean_mean']:.4f} "
                        f"| {r['gca384_mse_clean_mean']:.4f} |\n")

            f.write("\n## 128-d Projection Space\n\n")
            f.write("| SNR | cos(proj(noisy),proj(clean)) | cos(proj(GCA),proj(clean)) | Δcos | MSE(proj(noisy)) | MSE(proj(GCA)) |\n")
            f.write("|-----|----------------------------|---------------------------|------|-----------------|----------------|\n")
            for snr_label, r in results_by_snr.items():
                delta = r['proj_gca_cos_clean_mean'] - r['proj_noisy_cos_clean_mean']
                f.write(f"| {snr_label} "
                        f"| {r['proj_noisy_cos_clean_mean']:.4f}±{r['proj_noisy_cos_clean_std']:.4f} "
                        f"| {r['proj_gca_cos_clean_mean']:.4f}±{r['proj_gca_cos_clean_std']:.4f} "
                        f"| {delta:+.4f} "
                        f"| {r['proj_noisy_mse_clean_mean']:.4f} "
                        f"| {r['proj_gca_mse_clean_mean']:.4f} |\n")

            f.write("\n## Interpretation\n\n")
            f.write("- **Δcos > 0 in 128-d but ≈ 0 in 384-d**: GCA improves discriminative alignment "
                    "in the downstream projection space without raw feature reconstruction → "
                    "\"discriminative subspace restoration\" (not denoising).\n")
            f.write("- **Δcos > 0 in both**: GCA genuinely moves features closer to clean in all spaces.\n")
            f.write("- **Δcos ≈ 0 everywhere**: GCA contributes via a mechanism other than feature restoration "
                    "(e.g., complementary information injection).\n")

        logging.info(f"Saved Markdown: {md_path}")

        # === Generate plots ===
        make_plots(results_by_snr, args.out_dir)

    logging.info("Done.")


if __name__ == '__main__':
    main()
