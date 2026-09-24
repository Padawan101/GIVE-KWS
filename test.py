import PIL.Image
import transformers
import argparse
import copy
import os
import glob 
import shutil
from loader.dataloader_test import get_test_dataloader

from sklearn.metrics import roc_curve, roc_auc_score
from scipy.optimize import brentq
from scipy.interpolate import interp1d
from time import time
import logging
import csv

import os
import sys
import random
import math
import numpy as np
import time
from tqdm import tqdm
import torch
from torch.optim.lr_scheduler import MultiStepLR
import torch.distributed as dist
from torch.backends import cudnn
import torch.nn as nn
import socket
import copy
import glob
from collections import OrderedDict
import torch.multiprocessing as mp
from torch.cuda.amp import GradScaler, autocast
from library.layers import *
from library.optim import Lookahead
from library.utils.message import Message, LogType, get_log_header
from library.train_helper import get_module, printer

from tabulate import tabulate
import whisper
from model.lipreading import video_encoder


from pytorch_optimizer import Ranger
from model.wbmodel import *
from model.cosafind import *
from model.atmodelphone import *
from model.tva_model import TVA_KWS_PLCL_AVmask
from model.clap_phn import ContrastiveLoss_mask
import pickle
sys.setrecursionlimit(10000) # zqs


def compute_eer(label, pred):
    fpr, tpr, threshold = roc_curve(label, pred)
    fnr = 1 - tpr

    eer_threshold = threshold[np.nanargmin(np.absolute((fnr - fpr)))]
    eer_1 = fpr[np.nanargmin(np.absolute((fnr - fpr)))]
    eer_2 = fnr[np.nanargmin(np.absolute((fnr - fpr)))]

    eer = (eer_1 + eer_2) / 2
    return eer

class EER(nn.Module):
    def __init__(self):
        super(EER, self).__init__()
        self.score = 0.0
        self.count = 0.0

    def forward(self, y_true, y_pred):
        label_np = y_true.flatten()  # Convert to numpy array
        pred_np = y_pred.flatten()  # Convert to numpy array

        eer_value = compute_eer(label_np, pred_np)

        self.score += eer_value
        self.count += 1

        return torch.tensor(self.score / self.count)


def log_ts(msg):
    pass

def _assert_vgm_keys(match, path):
    """E1: Raise if flamingo_gca / denoise_masking / frame_reliability keys are missing or unexpected."""
    critical = ['flamingo_gca', 'denoise_masking', 'frame_reliability']
    missing = [k for k in match.missing_keys if any(x in k for x in critical)]
    unexpected = [k for k in match.unexpected_keys if any(x in k for x in critical)]
    if missing or unexpected:
        error_msg = f"Strict loading failed for VGM components in {path}.\nMissing: {missing}\nUnexpected: {unexpected}"
        logging.error(error_msg)
        raise RuntimeError(error_msg)


def validation(model, Val_dataloader, desc="Validating", video_ablation_mode='none',
               dump_csv_path=None, subset_name=None, test_item=None, modality=None):
    model.eval()
    pred_tva_va = []

    label_list = []
    
    batch_pair_ids = []
    batch_scores = []
    batch_labels = []

    batch_score_tv, batch_score_ta, batch_score_vv, batch_score_va, batch_score_av, batch_score_aa = [], [], [], [], [], []

    r_hat_sum = 0.0
    r_hat_count = 0
    g_sum = 0.0
    g_count = 0

    log_ts(f"[TIMING] Entered validation(), about to iterate dataloader")
    with torch.no_grad():
        first_batch = True
        n = 0
        for data, meta, fa_path in tqdm(Val_dataloader, desc=desc, ncols=100, leave=False, file=sys.stderr, dynamic_ncols=True):
            if first_batch:
                log_ts(f"[TIMING] Got first batch")
                first_batch = False
            n += 1

            for key in data:
                data[key] = data[key].cuda()

            ret_inter = (dump_csv_path is not None)
            outputs = model(data, meta, fa_path, modality='tva_va', video_ablation_mode=video_ablation_mode, return_intermediates=ret_inter)
            prob_tva_va = outputs[0]
            
            if len(outputs) >= 27:
                if len(outputs) >= 28:
                    intermediates = outputs[-1]
                    # glm_xmodal_ratio = outputs[-2]
                    # glm_entropy = outputs[-3]
                    # glm_skip_ratio = outputs[-4]
                    # per_sample_kl = outputs[-5]
                    # inv_teacher_mask_ratio = outputs[-6]
                    # inv_loss = outputs[-7]
                    g_out = outputs[-8]
                    r_hat_out = outputs[-9]
                else:
                    intermediates = None
                    # glm_xmodal_ratio = outputs[-1]
                    # glm_entropy = outputs[-2]
                    # glm_skip_ratio = outputs[-3]
                    # per_sample_kl = outputs[-4]
                    # inv_teacher_mask_ratio = outputs[-5]
                    # inv_loss = outputs[-6]
                    g_out = outputs[-7]
                    r_hat_out = outputs[-8]

                if r_hat_out is not None:
                    # E2 fix: exclude padding from r_hat average
                    mask = data['com_audi_mask']  # [B, T, 1], already on cuda
                    r_hat_masked = (r_hat_out * mask).sum() / mask.sum().clamp(min=1e-8)
                    r_hat_sum += r_hat_masked.item()
                    r_hat_count += 1
                if g_out is not None:
                    mask = data['com_audi_mask']
                    g_masked = (g_out * mask).sum() / mask.sum().clamp(min=1e-8)
                    g_sum += g_masked.item()
                    g_count += 1

            if ret_inter and intermediates is not None:
                w = model.fc_tva_va.weight.squeeze(0)
                b = model.fc_tva_va.bias.squeeze(0)
                w_tv, w_ta, w_vv, w_va, w_av, w_aa = w.split(100)
                
                def path_score(embd, w_slice):
                    logits = torch.matmul(embd, w_slice) + b / 6.0
                    return torch.sigmoid(logits).cpu().numpy().tolist()
                
                batch_score_tv.extend(path_score(intermediates['embd_t_v'], w_tv))
                batch_score_ta.extend(path_score(intermediates['embd_t_a'], w_ta))
                batch_score_vv.extend(path_score(intermediates['embd_v_v'], w_vv))
                batch_score_va.extend(path_score(intermediates['embd_v_a'], w_va))
                batch_score_av.extend(path_score(intermediates['embd_a_v'], w_av))
                batch_score_aa.extend(path_score(intermediates['embd_a_a'], w_aa))

            outputs_val_tva_va = torch.sigmoid(prob_tva_va).cpu().numpy()

            pred_tva_va.extend(outputs_val_tva_va[:,0])

            label = meta['label'].cuda()
            label = label.unsqueeze(-1).float()
            label_list.extend(list(label[:,0].cpu().numpy()))

            if dump_csv_path is not None:
                if 'pair_id' in meta:
                    batch_pair_ids.extend(meta['pair_id'])
                else:
                    batch_pair_ids.extend(["unknown"] * len(outputs_val_tva_va))
                batch_scores.extend(outputs_val_tva_va[:,0].tolist())
                batch_labels.extend(label[:,0].cpu().numpy().astype(int).tolist())

        # Calculating AUC
        roc_auc_tva_va = round(roc_auc_score(label_list, pred_tva_va), 4)    # TVA

        # Calculating EER
        eer_tva_va = round(compute_eer(label_list, pred_tva_va), 4)

        if r_hat_count > 0:
            avg_r_hat = r_hat_sum / r_hat_count
            logging.info(f"{desc} avg r_hat = {avg_r_hat:.4f}")
        if g_count > 0:
            avg_g = g_sum / g_count
            logging.info(f"{desc} avg local_gate = {avg_g:.4f}")
            
        if dump_csv_path is not None:
            import csv
            with open(dump_csv_path, 'a', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                if batch_score_tv:
                    for pid, s, l, s_aa, s_ta, s_va, s_av, s_tv, s_vv in zip(batch_pair_ids, batch_scores, batch_labels, batch_score_aa, batch_score_ta, batch_score_va, batch_score_av, batch_score_tv, batch_score_vv):
                        writer.writerow([pid, subset_name, test_item, modality, l, s, s_aa, s_ta, s_va, s_av, s_tv, s_vv])
                else:
                    for pid, s, l in zip(batch_pair_ids, batch_scores, batch_labels):
                        writer.writerow([pid, subset_name, test_item, modality, l, s])
    
    model.train()
    AUC = [roc_auc_tva_va]
    EER = [eer_tva_va]

    log_ts(f"[TIMING] validation() returning, processed {n} batches")
    return AUC, EER

def predict_unlabeled(model, val_dataloader, max_test_samples=None):
    """Inference-only mode for unlabeled test set."""
    model.eval()
    results = []
    with torch.no_grad():
        for data, meta, fa_path in tqdm(val_dataloader, desc="Predicting", ncols=100):
            for key in data:
                data[key] = data[key].cuda()
            prob_tva_va = model(data, meta, fa_path, modality='tva_va')[0]
            scores = torch.sigmoid(prob_tva_va).cpu().numpy()
            for i in range(len(scores)):
                results.append(float(scores[i, 0]))
                if max_test_samples is not None and len(results) >= max_test_samples:
                    break
            if max_test_samples is not None and len(results) >= max_test_samples:
                break
    model.train()
    return results


def test(args):

    with torch.cuda.device(0):

        import re
        if args.model_path.endswith('.pth'):
            match = re.search(r'epoch(\d+)\.pth$', args.model_path)
            if match:
                epoch_num = int(match.group(1))
                args.bgn_epoch = epoch_num
                args.end_epoch = epoch_num
                args.model_path = os.path.dirname(args.model_path)
                if args.model_path and not args.model_path.endswith('/'):
                    args.model_path += '/'
            elif not args.model_path.endswith('/'):
                args.model_path += '/'

        # 初始化模型
        torch.manual_seed(args.net_init_seed)
        torch.cuda.manual_seed_all(args.net_init_seed)
        np.random.seed(args.seed)
        random.seed(args.seed)
        torch.backends.cudnn.deterministic = True

        network_class  = globals()[args.network]
        import inspect
        if 'args' in inspect.signature(network_class.__init__).parameters:
            model = network_class(args=args)
        else:
            model = network_class()

        if hasattr(model, 'flamingo_gca') and args.force_w_zero:
            model.flamingo_gca.override_w_zero = True
            print("==========================================================")
            print("!!! WARNING: OVERRIDING FLAMINGO GCA WEIGHT W TO 0 !!!")
            print("==========================================================")
        model = model.cuda()

        if getattr(args, 'unlabeled', False):
            # ==== Unlabeled inference mode ====
            if not getattr(args, 'use_lmdb', False):
                raise ValueError("--unlabeled requires --use_lmdb")

            from loader.dataloader_lmdb import get_test_dataloader_lmdb
            subsets = args.unlabeled_subsets.split(",")
            unlabeled_loaders = {}
            for subset in subsets:
                # snr_list=None → read clean com_audi_fea from LMDB
                unlabeled_loaders[subset] = get_test_dataloader_lmdb(
                    args, subset_name=subset, snr_list=None,
                    max_test_samples=getattr(args, 'max_test_samples', None)
                )

            for epoch in range(args.bgn_epoch, args.end_epoch + 1):
                ckpt_path = args.model_path + f"epoch{epoch}.pth"
                if not os.path.exists(ckpt_path):
                    logging.warning(f"Checkpoint not found: {ckpt_path}, skipping epoch {epoch}")
                    continue
                state_dict = torch.load(ckpt_path, map_location="cpu")
                match = model.load_state_dict(state_dict["state_dict"], strict=False)
                model = model.cuda()
                _assert_vgm_keys(match, ckpt_path)
                logging.info(f"loaded epoch {epoch}")

                inset_preds = []
                outset_preds = []
                
                for subset, loader in unlabeled_loaders.items():
                    logging.info(f"Predicting {subset}...")
                    preds = predict_unlabeled(model, loader, max_test_samples=getattr(args, 'max_test_samples', None))
                    if 'seen' in subset and 'unseen' not in subset:
                        inset_preds = preds
                    elif 'unseen' in subset:
                        outset_preds = preds

                output_csv = os.path.join(args.output_csv_dir, f"predictions_epoch{epoch}.csv")
                os.makedirs(os.path.dirname(output_csv) if os.path.dirname(output_csv) else '.', exist_ok=True)
                
                with open(output_csv, "w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=["id", "type", "prediction"])
                    writer.writeheader()
                    for i, pred in enumerate(inset_preds):
                        writer.writerow({'id': i, 'type': 'inset', 'prediction': pred})
                    for i, pred in enumerate(outset_preds):
                        writer.writerow({'id': i, 'type': 'outset', 'prediction': pred})
                        
                logging.info(f"✅ Wrote merged predictions to {output_csv} (inset: {len(inset_preds)}, outset: {len(outset_preds)})")
            return  # done, skip labeled validation below

        # ==== Original labeled validation mode ====
        Inset_Test_dataloaders = {}
        Outset_Test_dataloaders = {}

        if args.test_snrs:
            test_snr_list = [int(i) if i != 'clean' else 'clean' for i in args.test_snrs.split(',')]
        else:
            test_snr_list = [5, 0, -5, -10]

        if getattr(args, 'use_lmdb', False):
            from loader.dataloader_lmdb import get_test_dataloader_lmdb
            import multiprocessing as std_mp
            shared_snr = std_mp.get_context("spawn").Value('i', -32768) # -32768 means clean
            eval_parts = [p.strip() for p in args.eval_csv.split(',')]
            inset_name = next((p for p in eval_parts if 'seen' in p and 'unseen' not in p), 'eval_seen')
            outset_name = next((p for p in eval_parts if 'unseen' in p), 'eval_unseen')
            inset_name = inset_name.replace('.csv', '').replace('_enroll_text', '')
            outset_name = outset_name.replace('.csv', '').replace('_enroll_text', '')

            inset_loader  = get_test_dataloader_lmdb(args, inset_name,   shared_snr=shared_snr)
            outset_loader = get_test_dataloader_lmdb(args, outset_name, shared_snr=shared_snr)
            snr_modes = ["clean"] + [snr for snr in test_snr_list if snr != "clean"]            
            logging.info("Testing data summary ({}/{}): {}".format(inset_name, outset_name, len(inset_loader)))
            logging.info("Testing snr items: clean & {}".format(test_snr_list))
        else:
            Inset_Test_dataloaders = {}
            Outset_Test_dataloaders = {}
            Inset_Test_dataloaders['clean']  = get_test_dataloader(args, type='inset',  snr_list=None)
            Outset_Test_dataloaders['clean'] = get_test_dataloader(args, type='outset', snr_list=None)
            for snr in test_snr_list:
                test_item = f'{snr} dB'
                Inset_Test_dataloaders[test_item]  = get_test_dataloader(args, type='inset',  snr_list=[snr])
                Outset_Test_dataloaders[test_item] = get_test_dataloader(args, type='outset', snr_list=[snr])
            
            snr_modes = list(Inset_Test_dataloaders.keys())

            logging.info("Testing data summary: {}".format(len(Inset_Test_dataloaders['clean'])))
            logging.info("Testing snr items: clean & {}".format(test_snr_list))

        for epoch in range(args.bgn_epoch, args.end_epoch + 1):

            path = args.model_path + 'epoch' + str(epoch) + '.pth'
            if not os.path.exists(path):
                logging.warning(f"Checkpoint not found: {path}, skipping epoch {epoch}")
                continue
            state_dict = torch.load(path, map_location='cpu')
            match = model.load_state_dict(state_dict["state_dict"], strict=False)
            model = model.cuda()
            logging.info("load {}, {}".format(path, match))

            # E1 Fix: Ensure critical modules are loaded properly
            _assert_vgm_keys(match, path)

            if getattr(args, 'dump_scores', '') != '':
                os.makedirs(args.dump_scores, exist_ok=True)
                run_name = os.path.basename(args.model_path.rstrip('/'))
                dump_csv_path = os.path.join(args.dump_scores, f"{run_name}_epoch{epoch}_scores.csv")
                with open(dump_csv_path, 'w', newline='', encoding='utf-8') as f:
                    f.write("pair_id,subset,snr,modality,label,score,score_aa,score_ta,score_va,score_av,score_tv,score_vv\n")
            else:
                dump_csv_path = None

            table_eval_inset  = []
            table_eval_outset = []

            headers = ["SNR", "AUC_TVA_VA", "EER_TVA_VA"]

            total_scenarios = len(snr_modes)
            for i, mode in enumerate(snr_modes, 1):
                test_item = mode if isinstance(mode, str) else f"{mode} dB"
                if getattr(args, 'use_lmdb', False):
                    with shared_snr.get_lock():
                        shared_snr.value = -32768 if mode == "clean" else int(mode)
                    curr_inset_loader = inset_loader
                    curr_outset_loader = outset_loader
                else:
                    curr_inset_loader = Inset_Test_dataloaders[test_item]
                    curr_outset_loader = Outset_Test_dataloaders[test_item]

                logging.info("Testing: {} Scenario".format(test_item))

                row_inset   = [test_item]
                row_outset  = [test_item]

                desc_in = f"[{i}/{total_scenarios}] Inset ({test_item})"
                log_ts(f"[TIMING] About to call validation() for {test_item} (Inset)")
                Inset_AUC,  Inset_EER  = validation(model, curr_inset_loader, desc=desc_in, video_ablation_mode=getattr(args, 'video_ablation_mode', 'none'),
                                                    dump_csv_path=dump_csv_path, subset_name='inset', test_item=test_item, modality='tva_va')
                row_inset.extend(Inset_AUC)
                row_inset.extend(Inset_EER)
                logging.info(f"[{i}/{total_scenarios} {test_item}] Inset AUC={row_inset[1]:.4f} EER={row_inset[2]:.4f}")
                
                desc_out = f"[{i}/{total_scenarios}] Outset ({test_item})"
                log_ts(f"[TIMING] About to call validation() for {test_item} (Outset)")
                Outset_AUC, Outset_EER = validation(model, curr_outset_loader, desc=desc_out, video_ablation_mode=getattr(args, 'video_ablation_mode', 'none'),
                                                    dump_csv_path=dump_csv_path, subset_name='outset', test_item=test_item, modality='tva_va')
                row_outset.extend(Outset_AUC)
                row_outset.extend(Outset_EER)
                logging.info(f"[{i}/{total_scenarios} {test_item}] Outset AUC={row_outset[1]:.4f} EER={row_outset[2]:.4f}")

                table_eval_inset.append(row_inset)
                table_eval_outset.append(row_outset)

            tabulate_eval_inset  = tabulate(table_eval_inset, headers=headers, tablefmt="fancy_grid")
            tabulate_eval_outset = tabulate(table_eval_outset, headers=headers, tablefmt="fancy_grid")

            logging.info(f"Inset Results: \n{tabulate_eval_inset}")
            logging.info(f"Outset Results:\n{tabulate_eval_outset}")

            # Average AUC / EER across all SNR scenarios
            avg_inset_auc  = sum(r[1] for r in table_eval_inset)  / len(table_eval_inset)
            avg_inset_eer  = sum(r[2] for r in table_eval_inset)  / len(table_eval_inset)
            avg_outset_auc = sum(r[1] for r in table_eval_outset) / len(table_eval_outset)
            avg_outset_eer = sum(r[2] for r in table_eval_outset) / len(table_eval_outset)
            logging.info(f"Avg Inset  AUC={avg_inset_auc:.4f}  EER={avg_inset_eer:.4f}")
            logging.info(f"Avg Outset AUC={avg_outset_auc:.4f}  EER={avg_outset_eer:.4f}")

        logging.info("*"*150)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--test_snrs',     type=str,   default='0,5,10')
    parser.add_argument('--eval_csv',      type=str,   default='eval_seen_enroll_text.csv,eval_unseen_enroll_text.csv')
    parser.add_argument('--datalist_dir',  type=str,   default='./local_data/dataset_list')
    parser.add_argument('--prob_addNoise', type=float, default=1.0)
    parser.add_argument('--batch_size',     type=int,   default=128, help='Max sentence number used for training and testing')
    parser.add_argument('--bgn_epoch',     type=int,   default=2)
    parser.add_argument('--end_epoch',     type=int,   default=3)
    parser.add_argument('--network',       type=str,   default='TVA_KWS_PLCL_AVmask')
    parser.add_argument('--seed',          type=int,   default=27863875)
    parser.add_argument('--net_init_seed', type=int,   default=27863875)

    parser.add_argument('--out_dir',       type=str,   default='./test')
    parser.add_argument('--model_path',    type=str,   default='./train/cfg1/model/')


    parser.add_argument('--test_mode',     type=str,   default='score', choices=['score', 'feat'])
    parser.add_argument('--test_dataset',  type=str,   default='both',  choices=['seen', 'unseen', 'both'])
    parser.add_argument('--force_w_zero',  action='store_true', help='Force w=0 during evaluation')
    parser.add_argument('--use_lmdb',      action='store_true', help='Use LMDB dataset')
    parser.add_argument('--lmdb_dir', type=str, default='./local_data/lmdb', help='Directory containing feature-LMDB subsets')
    parser.add_argument('--num_workers', type=int, default=8, help='Number of CPU workers for DataLoader')

    parser.add_argument('--maxlen_text',   type=int,   default=40)
    parser.add_argument('--maxlen_vide',   type=int,   default=50)
    parser.add_argument('--maxlen_audi',   type=int,   default=100)

    # Ablation
    parser.add_argument('--ablate_video', action='store_true', help='Zero out video features during inference')
    parser.add_argument('--video_ablation_mode', type=str, default='none',
                        choices=['none', 'zero', 'drop'],
                        help='Video ablation: none=full, zero=zero-out features, drop=truly skip video paths')

    # Unlabeled inference mode
    parser.add_argument('--unlabeled', action='store_true',
                        help='Inference-only mode for unlabeled test set')
    parser.add_argument('--unlabeled_subsets', type=str,
                        default='eval_seen_unlabeled,eval_unseen_unlabeled',
                        help='Comma-separated unlabeled subsets')
    parser.add_argument('--output_csv_dir', type=str,
                        default='./predictions/',
                        help='Directory to write prediction CSVs')
    parser.add_argument('--max_test_samples', type=int, default=None,
                        help='Limit the number of test samples to evaluate (e.g. 100 for dummy leaderboard)')

    # VGM fix flags
    parser.add_argument('--vgm_mode', type=str, default='original',
                        choices=['original', 'fixed', 'flamingo'],
                        help='VGM: original=broken (1+mask)+KLD, fixed=sigmoid gating+MSE+zero-init, flamingo=GCA')
    parser.add_argument('--vgm_conv3', action='store_true',
                        help='Add 3rd Conv1D layer in VGM')
    parser.add_argument('--vgm_gate', type=str, default='sigmoid',
                        choices=['sigmoid', 'film'],
                        help='Gating mechanism when vgm_mode=fixed')

    # Flamingo GCA flags
    parser.add_argument('--gca_fusion', type=str, default='convex',
                        choices=['additive', 'convex'],
                        help='GCA fusion mode: additive (Whisper-Flamingo) or convex (default)')
    parser.add_argument('--gca_layers', type=int, default=1,
                        help='Number of stacked GCA layers')
    parser.add_argument('--gca_heads', type=int, default=6,
                        help='Number of attention heads in GCA')
    parser.add_argument('--gca_ffw_ratio', type=int, default=4,
                        help='FFW hidden layer multiplier')
    parser.add_argument('--vgm_local_gate', action='store_true',
                        help='Stage 2: enable FrameReliabilityPredictor (flamingo only)')
    parser.add_argument('--lambda_router', type=float, default=1.0,
                        help='Stage 2 router loss weight')
    parser.add_argument('--reliability_tau', type=float, default=1.0,
                        help='Stage 2 reliability target temperature')

    parser.add_argument('--video_encoder', type=str, default='cnn_resnet',
                        choices=['cnn_resnet', 'avhubert', 'avhubert_base'],
                        help='Which video encoder architecture to use')
    parser.add_argument('--avhubert_lmdb_dir', type=str, default='./local_data/lmdb_avhubert',
                        help='Directory containing AV-HuBERT feature-LMDB subsets')
    
    parser.add_argument('--dump_scores', type=str, default='',
                        help='Directory to dump per-trial scores CSV. If empty, scores are not dumped.')

    args = parser.parse_args()
    args.Mem_bank=None

    os.makedirs(args.out_dir, exist_ok=True)
    logging.basicConfig(
        filename=os.path.join(args.out_dir, 'test.log'),
        level=logging.DEBUG,
        format='[%(asctime)s][%(levelname)s]  %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )


    test(args)

    print('finished !!!')


