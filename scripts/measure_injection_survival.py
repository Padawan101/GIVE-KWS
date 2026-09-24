import os
import argparse
import torch
import torch.nn.functional as F
from tqdm import tqdm
import numpy as np

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.tva_model import TVA_KWS_PLCL_AVmask
from loader.dataloader_lmdb import get_test_dataloader_lmdb
import multiprocessing as std_mp

def cosine_per_sample(a, b, mask):
    """
    Mean cosine similarity across valid frames, per sample.
    a, b: [B, T, D]
    mask: [B, T, 1]
    Returns: [B]
    """
    if a is None or b is None:
        return torch.zeros(mask.shape[0])
    cos = F.cosine_similarity(a, b, dim=-1, eps=1e-8)  # [B, T]
    valid = mask.squeeze(-1)  # [B, T]
    cos_masked = cos * valid
    n_valid = valid.sum(dim=1).clamp(min=1e-8)
    return cos_masked.sum(dim=1) / n_valid

def load_model(args, ckpt_path, device='cuda'):
    ckpt = torch.load(ckpt_path, map_location='cpu')
    model = TVA_KWS_PLCL_AVmask(embedding=128, args=args)
    state_dict = ckpt['state_dict'] if 'state_dict' in ckpt else ckpt['model_state_dict']
    match = model.load_state_dict(state_dict, strict=False)
    
    # Check for GCA key mismatches to ensure we loaded the right weights
    if hasattr(model, 'flamingo_gca'):
        missing_gca = [k for k in match.missing_keys if k.startswith('flamingo_gca')]
        assert not missing_gca, f"Missing GCA keys in checkpoint: {missing_gca}"
    else:
        unexpected_gca = [k for k in match.unexpected_keys if k.startswith('flamingo_gca')]
        assert not unexpected_gca, f"Unexpected GCA keys in checkpoint: {unexpected_gca}"
        
    model.to(device)
    model.eval()
    return model

def measure_survival(model, dataloader):
    stats = {
        'P1_raw': [], 'P1_gca': [],
        'P2_raw': [], 'P2_gca': [],
        'P3_raw': [], 'P3_gca': [],
    }

    with torch.no_grad():
        for data, meta, fa_path in tqdm(dataloader, desc="Measuring", ncols=100):
            # Move specific tensors to device (not the whole dict, some are strings/lists)
            for key in ['anc_audi_fea', 'anc_audi_mask', 'com_audi_fea', 'com_audi_mask',
                        'anc_phn_list', 'anc_text_fea', 'anc_text_mask', 'com_phn_list',
                        'com_text_fea', 'com_text_mask', 'anc_vide_fea', 'anc_vide_mask',
                        'com_vide_fea', 'com_vide_mask', 'clean_com_audi_fea']:
                if key in data and isinstance(data[key], torch.Tensor):
                    data[key] = data[key].cuda()

            # Pass return_intermediates=True
            returns = model(data, meta, fa_path, modality='tva_va', video_ablation_mode='none', return_intermediates=True)
            intermediates = returns[-1]
            
            mask = intermediates['mask']
            
            # P1: 384d pre-projection
            if intermediates.get('gca_384') is not None:
                stats['P1_raw'].append(cosine_per_sample(intermediates['raw_384'], intermediates['clean_384'], mask).cpu())
                stats['P1_gca'].append(cosine_per_sample(intermediates['gca_384'], intermediates['clean_384'], mask).cpu())
            
            # P2: 128d post-projection
            if intermediates.get('proj_gca_128') is not None:
                stats['P2_raw'].append(cosine_per_sample(intermediates['proj_noisy_128'], intermediates['proj_clean_128'], mask).cpu())
                stats['P2_gca'].append(cosine_per_sample(intermediates['proj_gca_128'], intermediates['proj_clean_128'], mask).cpu())

            # P3: 128d post-adapter (MAM)
            if intermediates.get('mam_gca_128') is not None:
                stats['P3_raw'].append(cosine_per_sample(intermediates['mam_noisy_128'], intermediates['mam_clean_128'], mask).cpu())
                stats['P3_gca'].append(cosine_per_sample(intermediates['mam_gca_128'], intermediates['mam_clean_128'], mask).cpu())

    result = {}
    for k, v in stats.items():
        if len(v) > 0:
            result[k] = torch.cat(v, dim=0).mean().item()
        else:
            result[k] = 0.0
            
    return result

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt_path', type=str, required=True)
    parser.add_argument('--snr', type=str, default='all', choices=['clean', '5', '0', '-5', '-10', 'all'])
    parser.add_argument('--subset', type=str, default='eval_unseen')
    
    # Model architecture args needed for TVA_KWS_PLCL_AVmask
    parser.add_argument('--vgm_mode', type=str, default='flamingo', choices=['original', 'fixed', 'flamingo'])
    parser.add_argument('--gca_fusion', type=str, default='convex', choices=['additive', 'convex'])
    parser.add_argument('--gca_layers', type=int, default=1)
    parser.add_argument('--gca_heads', type=int, default=6)
    parser.add_argument('--gca_ffw_ratio', type=int, default=4)
    parser.add_argument('--vgm_local_gate', action='store_true')
    parser.add_argument('--lambda_router', type=float, default=1.0)
    parser.add_argument('--video_encoder', type=str, default='avhubert', choices=['cnn_resnet', 'avhubert', 'avhubert_base'])
    parser.add_argument('--avhubert_lmdb_dir', type=str, default='./local_data/lmdb_avhubert')
    parser.add_argument('--lmdb_dir', type=str, default='./local_data/lmdb_lip_roi')
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--prob_addNoise', type=float, default=1.0)
    parser.add_argument('--gpu_global_rank', type=int, default=0)
    
    args = parser.parse_args()

    # Model initialisation seeds
    args.seed = 27863875
    args.net_init_seed = 27863875

    print(f"Loading checkpoint: {args.ckpt_path}")
    model = load_model(args, args.ckpt_path)

    # Force dataset path for LMDB
    args.lmdb_dir = './local_data/lmdb_lip_roi'
    args.avhubert_lmdb_dir = './local_data/lmdb_avhubert'

    snr_list = ['clean', '5', '0', '-5', '-10'] if args.snr == 'all' else [args.snr]
    
    # Set up dataloader environment
    shared_snr = std_mp.get_context("spawn").Value('i', -32768)
    loader = get_test_dataloader_lmdb(args, args.subset, shared_snr=shared_snr)
    
    # Measure in a single forward pass per SNR
    results = {}
    
    for snr in snr_list:
        print(f"\n--- Processing SNR: {snr} ---")
        
        with shared_snr.get_lock():
            shared_snr.value = -32768 if snr == 'clean' else int(snr)
        
        results[snr] = measure_survival(model, loader)
        
    print("\n\n" + "="*80)
    print(" D-0: Injection Survival Measurement Report ")
    print("="*80)
    print("Note: 'clean' SNR acts as a sanity check. All Δs should be ≈ 0, as noisy=clean.")
    print("| SNR | Δ_P1 (384d pre-proj) | Δ_P2 (128d post-proj) | Δ_P3 (128d post-MAM) |")
    print("|:---|:---:|:---:|:---:|")
    
    for snr in snr_list:
        r = results[snr]
        
        # Calculate Delta: cos(gca, clean) - cos(raw, clean)
        r_p1 = r['P1_gca'] - r['P1_raw']
        r_p2 = r['P2_gca'] - r['P2_raw']
        r_p3 = r['P3_gca'] - r['P3_raw']
        
        print(f"| {snr:>4} | {r_p1:+.4f} | {r_p2:+.4f} | {r_p3:+.4f} |")
        
        # Automatic judgement hints
        if snr == '-10':
            print(f"\n[Auto-Judgement Hint on -10dB]")
            if r_p1 > 0.01 and r_p2 < r_p1 * 0.3 and r_p3 < r_p1 * 0.3:
                print("⚠️ H-Pos (Dilution) signal: injection survives at P1 but decays heavily by P2/P3!")
            elif r_p1 < -0.01:
                print("🔥 Negative Injection signal: GCA actively pulls representation AWAY from clean features.")
                if r_p3 < r_p1:
                    print("   => And this deviation PERSISTS downstream (not attenuated by projection/adapter).")
            elif -0.01 <= r_p1 <= 0.01:
                print("ℹ️ Injection direction is NOT aligned with clean features (Δ_P1 ≈ 0).")
            else:
                print("H-Pos signal not cleanly detected (either no P1 injection, or it didn't decay by 70%).")

if __name__ == '__main__':
    main()
