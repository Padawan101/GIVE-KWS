import PIL.Image
import transformers
import argparse
import copy
import os
import glob 
import shutil
from loader.dataloader import get_train_dataloader, get_val_dataloader

from sklearn.metrics import roc_curve, roc_auc_score
from scipy.optimize import brentq
from scipy.interpolate import interp1d
from time import time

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
from torch.utils.tensorboard import SummaryWriter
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

class BMUF():
    def __init__(self, model, args, dist):
        momentums = []
        global_models = []
        for param in model.parameters():
            temp = torch.zeros_like(param, requires_grad=False)
            temp.copy_(param.data)
            global_models.append(temp)
            momentums.append(torch.zeros_like(param, requires_grad=False))
        momentums = torch.nn.utils.parameters_to_vector(momentums)
        global_models = torch.nn.utils.parameters_to_vector(global_models)

        self.momentums = momentums
        self.global_models = global_models
        self.bmuf_alpha = args.bmuf_alpha
        self.bmuf_bm = args.bmuf_bm
        self.bmuf_blr = args.bmuf_blr
        self.dist = dist

    def update(self, model):
        self.__update_param(model)

    def __update_param(self, model):
        size = float(self.dist.get_world_size())
        v = torch.nn.utils.parameters_to_vector(model.parameters())
        avg = v.detach().clone()
        self.dist.all_reduce(avg.data, op=dist.ReduceOp.SUM)
        avg.data /= size
        update = self.bmuf_bm * self.momentums + self.global_models
        grad = avg - update
        self.momentums.copy_(self.bmuf_blr * grad +
                             self.bmuf_bm * self.momentums)
        self.global_models.copy_(self.global_models + self.momentums)
        update = self.bmuf_bm * self.momentums + self.global_models
        v.data.copy_(v.detach() - self.bmuf_alpha * (v.detach() - update))
        torch.nn.utils.vector_to_parameters(v, model.parameters())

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

def validation(model, Val_dataloader, args, desc="Validating"):
    model.eval()
    pred_tva_va = []
    label_list = []

    with torch.no_grad():
        for data, meta, fa_path in tqdm(Val_dataloader, desc=desc, ncols=100, leave=False, file=sys.stderr, dynamic_ncols=True):

            for key in data:
                data[key] = data[key].cuda()

            outputs = model(data, meta, fa_path,
                            modality='tva_va',
                            video_ablation_mode=getattr(args, 'video_ablation_mode', 'none'))
            prob_tva_va = outputs[0]

            outputs_val_tva_va = torch.sigmoid(prob_tva_va).cpu().numpy()
            pred_tva_va.extend(outputs_val_tva_va[:, 0])

            label = meta['label'].cuda()
            label = label.unsqueeze(-1).float()
            label_list.extend(list(label[:, 0].cpu().numpy()))

        # Calculating AUC
        roc_auc_tva_va = round(roc_auc_score(label_list, pred_tva_va), 4)

        # Calculating EER
        eer_tva_va = round(compute_eer(label_list, pred_tva_va), 4)

    model.train()
    AUC = [roc_auc_tva_va]
    EER = [eer_tva_va]

    return AUC, EER


def train(args, LOG):
    print("DEBUG: Inside train function...")
    if args.gpu_world_size > 1:
        dist.init_process_group("nccl", init_method=args.initmethod, world_size=args.gpu_world_size, rank=args.gpu_global_rank)
        logtype=LogType.SYNC
    else:
        logtype=LogType.COMMON

    with torch.cuda.device(args.gpu_local_rank):
        print("DEBUG: Inside CUDA device context...")
        torch.manual_seed(args.net_init_seed)
        torch.cuda.manual_seed_all(args.net_init_seed)
        np.random.seed(args.seed)
        random.seed(args.seed)
        torch.backends.cudnn.deterministic = True

        LOG.log("rank: {}".format(args.gpu_local_rank))
        print("DEBUG: Logged rank.")

        if args.train_snrs:
            train_snr_list = [int(i) for i in args.train_snrs.split(',')]
        if getattr(args, 'use_lmdb', False):
            from loader.dataloader_lmdb import get_train_dataloader_lmdb, get_val_dataloader_lmdb
            train_dataloader = get_train_dataloader_lmdb(args, LOG, snr_list=train_snr_list)
        else:
            train_dataloader = get_train_dataloader(args, LOG, type='both', snr_list=train_snr_list)
        if args.gpu_global_rank == 0:
            LOG.log("train: {}".format(len(train_dataloader)))

        network_class  = globals()[args.network]
        import inspect
        if 'args' in inspect.signature(network_class.__init__).parameters:
            model = network_class(args=args)
        else:
            model = network_class()
        
        # Feature 2: Visual Multi-Task
        model.visual_multitask = args.visual_multitask
        # Feature 1: Intra-Word Contrastive
        model.intraWord_mode = args.intraWord_contrastive

        LOG.log("model: {}".format(model.__class__.__name__),
                    rank=args.gpu_global_rank, logtype=logtype, syncid=-1, syncheader="load previous model")
        model = model.cuda()
        LOG.log("gpu: {}".format(args.gpu_global_rank),
                    rank=args.gpu_global_rank, logtype=logtype, syncid=-1, syncheader="GPU Infomation")
        LOG.log("dataloader len: {}".format(len(train_dataloader)),
                    rank=args.gpu_global_rank, logtype=logtype, syncid=-1, syncheader="Dataset Summary")


        model = model.cuda()
        print("DEBUG: Model moved to CUDA.")

        # === TEMP DIAGNOSTIC: parameter requires_grad audit ===
        # with open("/workspace/MISP/MISP/diagnosis_results.txt", "a") as _f:
        #     _f.write("=" * 60 + "\n")
        #     _f.write("[PARAM_AUDIT] requires_grad summary\n")
        #     _f.write("=" * 60 + "\n")
        #     from collections import defaultdict
        #     groups = defaultdict(lambda: [0, 0])  # name_prefix -> [trainable_count, frozen_count]
        #     for name, p in model.named_parameters():
        #         prefix = name.split('.')[0]  # top-level module name
        #         if p.requires_grad:
        #             groups[prefix][0] += p.numel()
        #         else:
        #             groups[prefix][1] += p.numel()
        #     for prefix in sorted(groups):
        #         t, f = groups[prefix]
        #         total = t + f
        #         pct_frozen = f / total * 100 if total > 0 else 0
        #         flag = "  ⚠️ ALL FROZEN" if t == 0 else ("  ⚠️ PARTIALLY FROZEN" if f > 0 else "")
        #         _f.write(f"  {prefix:30s} trainable={t:>12,}  frozen={f:>12,}  ({pct_frozen:.1f}% frozen){flag}\n")
        #     _f.write("=" * 60 + "\n")
        # === END TEMP DIAGNOSTIC ===
        
        print("DEBUG: Initializing optimizer...")
        # 初始化优化器
        bmuf = None
        if args.gpu_world_size > 1:
            if args.use_bmuf:
                bmuf = BMUF(model, args, dist)
            else:
                model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu_local_rank])
        if args.optimizer == 'ADAM':
            optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr)
        elif args.optimizer == 'RANGER':
            optimizer = Ranger(filter(lambda p: p.requires_grad, model.train_module.parameters()), lr=args.lr)
        else:
            optimizer = torch.optim.SGD(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr, momentum=0.9, weight_decay=0.0, nesterov=True)
        print("DEBUG: Optimizer initialized.")

        if args.lr_half_epochs:
            lr_half_epochs = [int(i) for i in args.lr_half_epochs.split(',')]
        else:
            lr_half_epochs = [100000000000]

        scheduler = MultiStepLR(optimizer, milestones=lr_half_epochs, gamma=0.5)

        # Auto-resume: find the latest checkpoint in out_dir
        import glob as _glob
        import re as _re
        ckpt_files = _glob.glob(os.path.join(args.out_dir, "epoch*.pth"))
        if ckpt_files:
            # Extract epoch number from filenames and pick the latest
            def _get_epoch_num(path):
                m = _re.search(r'epoch(\d+)\.pth$', path)
                return int(m.group(1)) if m else -1
            latest_ckpt = max(ckpt_files, key=_get_epoch_num)
            LOG.log("Auto-resuming from checkpoint: {}".format(latest_ckpt))
            checkpoint = torch.load(latest_ckpt, map_location='cuda:{}'.format(args.gpu_local_rank))
            model.load_state_dict(checkpoint['state_dict'])
            if 'optimizer' in checkpoint:
                optimizer.load_state_dict(checkpoint['optimizer'])
            if 'scheduler' in checkpoint:
                scheduler.load_state_dict(checkpoint['scheduler'])
            if 'epoch' in checkpoint:
                args.start_epoch = checkpoint['epoch'] + 1
                LOG.log("Resumed at epoch {}".format(args.start_epoch))
            else:
                LOG.log("Warning: checkpoint has no epoch info, starting from epoch 0")
        else:
            LOG.log("No checkpoint found in {}, training from scratch".format(args.out_dir))

        if args.test_snrs:
            test_snr_list = [int(i) for i in args.test_snrs.split(',')]


        Inset_Val_dataloaders  = {}
        Outset_Val_dataloaders = {}
        if args.gpu_global_rank == 0:
            LOG.log("Logging Inset_Val_dataloaders")
        if getattr(args, 'use_lmdb', False):
            import multiprocessing as std_mp
            shared_snr = std_mp.get_context("spawn").Value('i', -32768)  # -32768 means clean

            inset_val_loader  = get_val_dataloader_lmdb(args, LOG, 'eval_seen',   shared_snr=shared_snr)
            outset_val_loader = get_val_dataloader_lmdb(args, LOG, 'eval_unseen', shared_snr=shared_snr)

            snr_modes = ["clean"] + test_snr_list

            if args.gpu_global_rank == 0:
                LOG.log(f"Val mode: LMDB shared loader, SNRs={snr_modes}")
        else:
            Inset_Val_dataloaders['clean']  = get_val_dataloader(args, LOG, type='inset', snr_list=None)
            for snr in test_snr_list:
                test_item = f'{snr}dB'
                Inset_Val_dataloaders[test_item]  = get_val_dataloader(args, LOG, type='inset', snr_list=[snr])

            if args.gpu_global_rank == 0:
                LOG.log("Logging Outset_Val_dataloaders")
            Outset_Val_dataloaders['clean'] = get_val_dataloader(args, LOG, type='outset', snr_list=None)
            for snr in test_snr_list:
                test_item = f'{snr}dB'
                Outset_Val_dataloaders[test_item] = get_val_dataloader(args, LOG, type='outset', snr_list=[snr])
            snr_modes = list(Inset_Val_dataloaders.keys())

        if args.gpu_global_rank == 0:
            LOG.log("Eval: {}".format(len(inset_val_loader) if getattr(args, 'use_lmdb', False) else len(Inset_Val_dataloaders['clean'])))
            LOG.log("Training seed: {}".format(args.seed))

        # Initialize TensorBoard writer (rank 0 only)
        writer = None
        if args.gpu_global_rank == 0:
            writer = SummaryWriter(log_dir=args.tb_dir)

        # Open /dev/tty directly so tqdm works inside spawned subprocess
        try:
            _tqdm_file = open('/dev/tty', 'w')
        except OSError:
            import sys
            _tqdm_file = sys.stderr
        end_epoch = args.epochs

        # R2 Tracking
        snr_loss_sum = {}
        snr_loss_count = {}
        # SNR-Balanced: per-SNR detection loss tracking (§0 检验2 + ongoing monitoring)
        snr_det_loss_sum = {}
        snr_det_loss_count = {}

        global_best_eer = float('inf')
        for epoch in range(args.start_epoch, end_epoch + 1):
            # Ensure DistributedSampler shuffles differently each epoch
            if hasattr(train_dataloader, 'sampler') and hasattr(train_dataloader.sampler, 'set_epoch'):
                train_dataloader.sampler.set_epoch(epoch)

            sum_of_last_displayed_loss = 0
            sum_of_last_displayed_loss_t_a   = 0
            sum_of_last_displayed_loss_a_a   = 0
            sum_of_last_displayed_loss_ta_a  = 0
            sum_of_last_displayed_loss_ta_va = 0
            sum_of_last_displayed_loss_tva_a = 0
            sum_of_last_displayed_loss_tva_va = 0

            sum_of_last_displayed_claploss_tv = 0
            sum_of_last_displayed_claploss_ta = 0
            sum_of_last_displayed_claploss_vv = 0
            sum_of_last_displayed_claploss_va = 0
            sum_of_last_displayed_claploss_av = 0
            sum_of_last_displayed_claploss_aa = 0

            sum_of_last_displayed_glm_loss = 0
            sum_of_last_displayed_denoised_loss = 0
            sum_of_last_displayed_visual_mt_loss = 0
            sum_of_last_displayed_intraword_loss = 0
            sum_of_last_displayed_router_loss = 0
            sum_of_last_displayed_local_gate = 0
            sum_of_last_displayed_inv_loss = 0
            sum_of_last_displayed_inv_mask_ratio = 0
            sum_of_last_displayed_glm_skip_ratio = 0
            sum_of_last_displayed_glm_entropy = 0
            sum_of_last_displayed_glm_xmodal_ratio = 0
            # Per-SNR inv_loss tracking
            snr_inv_loss_sum = {}
            snr_inv_loss_count = {}

            model.train()

            train_pbar = tqdm(enumerate(train_dataloader), total=len(train_dataloader),
                              desc=f"Epoch {epoch}", ncols=120, disable=(args.gpu_global_rank != 0),
                              file=_tqdm_file, dynamic_ncols=True)
            import time
            t_start = time.perf_counter()
            for i, data_element in train_pbar:
                torch.cuda.synchronize()
                t_data = time.perf_counter()
                time_data = t_data - t_start

                data, meta, fa_path = data_element

                for key in data:
                    data[key] = data[key].cuda()
                for key in meta:
                    if hasattr(meta[key], 'cuda'):
                        meta[key] = meta[key].cuda()

                optimizer.zero_grad()
                i = i + 1

                if getattr(args, 'max_steps', None) is not None and i > args.max_steps:
                    break

                t_start = time.perf_counter()

                torch.cuda.synchronize()
                t_fwd_start = time.perf_counter()
                prdic = model(data, meta, fa_path, modality='tva_va', video_ablation_mode=args.video_ablation_mode)
                torch.cuda.synchronize()
                time_fwd = time.perf_counter() - t_fwd_start

                if prdic != 0:
                    prob, claploss_tv, claploss_ta, claploss_vv, claploss_va, claploss_av, claploss_aa, loss_t_a, loss_a_a, loss_ta_a, loss_ta_va, loss_tva_a, loss_tva_va, glm_loss, denoised_loss, visual_mt_loss, intraword_loss, router_loss, per_sample_denoise_loss, r_hat, local_gate, inv_loss, inv_teacher_mask_ratio, per_sample_kl, glm_skip_ratio, glm_entropy, glm_xmodal_ratio = prdic
                else:
                    continue

                loss = loss_t_a + loss_a_a + loss_ta_a + loss_ta_va + loss_tva_a + loss_tva_va + claploss_tv * args.lambda_clap + claploss_ta * args.lambda_clap + claploss_vv * args.lambda_clap + claploss_va * args.lambda_clap + claploss_av * args.lambda_clap + claploss_aa * args.lambda_clap + glm_loss * args.lambda_glm + denoised_loss * args.lambda_denoise
                
                if args.visual_multitask is not None:
                    loss = loss + visual_mt_loss * args.visual_mt_weight

                if args.intraWord_contrastive is not None:
                    loss = loss + intraword_loss * args.intraWord_weight

                if args.vgm_mode == 'flamingo' and getattr(args, 'vgm_local_gate', False):
                    loss = loss + router_loss * args.lambda_router

                # Decision-Level Invariance
                if getattr(args, 'lambda_inv', 0) > 0:
                    loss = loss + inv_loss * args.lambda_inv

                sum_of_last_displayed_loss += loss.item()
                sum_of_last_displayed_loss_t_a    += loss_t_a.item()
                sum_of_last_displayed_loss_a_a    += loss_a_a.item()
                sum_of_last_displayed_loss_ta_a   += loss_ta_a.item()
                sum_of_last_displayed_loss_ta_va  += loss_ta_va.item()
                sum_of_last_displayed_loss_tva_a  += loss_tva_a.item()
                sum_of_last_displayed_loss_tva_va += loss_tva_va.item()

                sum_of_last_displayed_claploss_tv += claploss_tv.item()
                sum_of_last_displayed_claploss_ta += claploss_ta.item()
                sum_of_last_displayed_claploss_vv += claploss_vv.item()
                sum_of_last_displayed_claploss_va += claploss_va.item()
                sum_of_last_displayed_claploss_av += claploss_av.item()
                sum_of_last_displayed_claploss_aa += claploss_aa.item()

                sum_of_last_displayed_glm_loss += glm_loss.item()
                sum_of_last_displayed_denoised_loss += denoised_loss.item()
                sum_of_last_displayed_visual_mt_loss += visual_mt_loss.item()
                sum_of_last_displayed_intraword_loss += intraword_loss.item()
                if args.vgm_mode == 'flamingo' and getattr(args, 'vgm_local_gate', False):
                    sum_of_last_displayed_router_loss += router_loss.item()
                    if local_gate is not None:
                        sum_of_last_displayed_local_gate += local_gate.mean().item()

                # Decision-Level Invariance: accumulate unweighted inv_loss and mask ratio
                sum_of_last_displayed_inv_loss += inv_loss.item()
                sum_of_last_displayed_inv_mask_ratio += inv_teacher_mask_ratio.item()
                sum_of_last_displayed_glm_skip_ratio += glm_skip_ratio.item()
                sum_of_last_displayed_glm_entropy += glm_entropy.item()
                sum_of_last_displayed_glm_xmodal_ratio += glm_xmodal_ratio.item()

                # Decision-Level Invariance: per-SNR inv_loss tracking
                if getattr(args, 'lambda_inv', 0) > 0 and per_sample_kl is not None:
                    snrs_inv = meta.get('snr_used', None)
                    if snrs_inv is not None:
                        for b_i in range(len(snrs_inv)):
                            snr = snrs_inv[b_i].item()
                            if snr not in snr_inv_loss_sum:
                                snr_inv_loss_sum[snr] = 0.0
                                snr_inv_loss_count[snr] = 0
                            snr_inv_loss_sum[snr] += per_sample_kl[b_i].item()
                            snr_inv_loss_count[snr] += 1

                
                # R2 Tracking per-SNR loss
                if args.vgm_mode == 'flamingo' and per_sample_denoise_loss is not None:
                    snrs = meta.get('snr_used', [])
                    for b_i in range(len(snrs)):
                        snr = snrs[b_i].item()
                        if snr not in snr_loss_sum:
                            snr_loss_sum[snr] = 0.0
                            snr_loss_count[snr] = 0
                        snr_loss_sum[snr] += per_sample_denoise_loss[b_i].item()
                        snr_loss_count[snr] += 1

                # SNR-Balanced: per-SNR detection loss tracking (always, independent of vgm_mode)
                snrs_det = meta.get('snr_used', None)
                if snrs_det is not None:
                    _model_core_det = model.module if hasattr(model, 'module') else model
                    _label_det = meta['label']
                    with torch.no_grad():
                        _per_sample_det = _model_core_det.BCE_Loss_none(
                            prob, _label_det.unsqueeze(-1).float() if _label_det.dim() == 1 else _label_det
                        ).squeeze(-1)
                    for b_i in range(len(snrs_det)):
                        snr = snrs_det[b_i].item()
                        if snr not in snr_det_loss_sum:
                            snr_det_loss_sum[snr] = 0.0
                            snr_det_loss_count[snr] = 0
                        snr_det_loss_sum[snr] += _per_sample_det[b_i].item()
                        snr_det_loss_count[snr] += 1


                torch.cuda.synchronize()
                t_bwd_start = time.perf_counter()
                loss.backward()

                optimizer.step()
                torch.cuda.synchronize()
                time_bwd = time.perf_counter() - t_bwd_start

                # R2: R2 Tracking time
                if getattr(args, 'profile_time', False) and args.gpu_global_rank == 0 and i % 5 == 0:
                    train_pbar.write(f"[Perf] Step {i}: Data {time_data:.2f}s | Fwd {time_fwd:.2f}s | Bwd {time_bwd:.2f}s")
                    # Also update tqdm postfix to show it immediately
                    train_pbar.set_postfix({'D': f"{time_data:.2f}", 'F': f"{time_fwd:.2f}", 'B': f"{time_bwd:.2f}"})

                if i % args.display == 0 and i > 0:
                    # Total Loss 
                    displayed_loss = sum_of_last_displayed_loss / args.display
                    
                    # Attention Loss
                    displayed_loss_t_a = sum_of_last_displayed_loss_t_a / args.display
                    displayed_loss_a_a = sum_of_last_displayed_loss_a_a / args.display
                    displayed_loss_ta_a = sum_of_last_displayed_loss_ta_a / args.display
                    displayed_loss_ta_va = sum_of_last_displayed_loss_ta_va / args.display
                    displayed_loss_tva_a = sum_of_last_displayed_loss_tva_a / args.display
                    displayed_loss_tva_va = sum_of_last_displayed_loss_tva_va / args.display

                    # Phone-Level Contrastive Learning Loss
                    displayed_claploss_tv = sum_of_last_displayed_claploss_tv / args.display
                    displayed_claploss_ta = sum_of_last_displayed_claploss_ta / args.display
                    displayed_claploss_vv = sum_of_last_displayed_claploss_vv / args.display
                    displayed_claploss_va = sum_of_last_displayed_claploss_va / args.display
                    displayed_claploss_av = sum_of_last_displayed_claploss_av / args.display
                    displayed_claploss_aa = sum_of_last_displayed_claploss_aa / args.display

                    # Denoise Loss
                    displayed_glm_loss = sum_of_last_displayed_glm_loss / args.display
                    displayed_denoised_loss = sum_of_last_displayed_denoised_loss / args.display
                    
                    # Visual MT loss
                    displayed_visual_mt_loss = sum_of_last_displayed_visual_mt_loss / args.display
                    
                    # Intra-word loss
                    displayed_intraword_loss = sum_of_last_displayed_intraword_loss / args.display
                    if args.vgm_mode == 'flamingo' and getattr(args, 'vgm_local_gate', False):
                        displayed_router_loss = sum_of_last_displayed_router_loss / args.display
                        displayed_local_gate = sum_of_last_displayed_local_gate / args.display

                    loss_dict = {
                        'loss': displayed_loss,
                        'loss_t_a': displayed_loss_t_a,
                        'loss_a_a': displayed_loss_a_a,
                        'loss_ta_a': displayed_loss_ta_a,
                        'loss_ta_va': displayed_loss_ta_va,
                        'loss_tva_a': displayed_loss_tva_a,
                        'loss_tva_va': displayed_loss_tva_va,
                        'claploss_tv': displayed_claploss_tv,
                        'claploss_ta': displayed_claploss_ta,
                        'claploss_vv': displayed_claploss_vv,
                        'claploss_va': displayed_claploss_va,
                        'claploss_av': displayed_claploss_av,
                        'claploss_aa': displayed_claploss_aa,
                        'glm_loss': displayed_glm_loss,
                        'denoised_loss': displayed_denoised_loss,
                        'visual_mt_loss': displayed_visual_mt_loss,
                        'intraword_loss': displayed_intraword_loss,
                    }
                    if args.vgm_mode == 'flamingo' and getattr(args, 'vgm_local_gate', False):
                        loss_dict['router_loss'] = displayed_router_loss
                        loss_dict['gate_mean'] = displayed_local_gate

                    # Decision-Level Invariance (always log unweighted value)
                    displayed_inv_loss = sum_of_last_displayed_inv_loss / args.display
                    displayed_inv_mask_ratio = sum_of_last_displayed_inv_mask_ratio / args.display
                    loss_dict['inv_loss'] = displayed_inv_loss
                    loss_dict['inv_mask_ratio'] = displayed_inv_mask_ratio

                    # Direction A: contrastive alignment monitoring
                    if getattr(args, 'align_metric', 'mse') == 'contrastive':
                        loss_dict['glm_skip_ratio'] = sum_of_last_displayed_glm_skip_ratio / args.display
                        loss_dict['glm_entropy'] = sum_of_last_displayed_glm_entropy / args.display
                        loss_dict['glm_xmodal_ratio'] = sum_of_last_displayed_glm_xmodal_ratio / args.display
                    
                    # Track gate_alpha to see if VGM is slacking
                    _model_core = model.module if hasattr(model, 'module') else model
                    if hasattr(_model_core, 'denoise_masking') and hasattr(_model_core.denoise_masking, 'gate_alpha'):
                        loss_dict['gate_alpha_tanh'] = torch.tanh(_model_core.denoise_masking.gate_alpha).item()
                    # Track FlamingoGCA gate values
                    if hasattr(_model_core, 'flamingo_gca'):
                        gca_gates = _model_core.flamingo_gca.get_gate_values()
                        loss_dict.update(gca_gates)
                    # Track E4R learnable affine gate parameters
                    if hasattr(_model_core, 'frame_reliability_predictor'):
                        frp = _model_core.frame_reliability_predictor
                        loss_dict['gate_a'] = torch.sigmoid(frp.gate_a_raw).item()
                    formatted_log = ", ".join([f"{key}:{value:.3f}" for key, value in loss_dict.items()])
                    learning_rate = scheduler.get_last_lr()[0]
                    LOG.log(f"[TRAIN]: epoch:{epoch} part:{i} lr: {learning_rate} gpu:{args.gpu_global_rank}  [LOSS]: {formatted_log}", rank=args.gpu_global_rank, logtype=logtype, syncid=i, syncheader="epoch{0} part{1}".format(epoch, i))

                    if args.gpu_global_rank == 0:
                        train_pbar.set_postfix({"loss": f"{displayed_loss:.3f}", "lr": f"{learning_rate:.5f}"}, refresh=False)
                        global_step = epoch * len(train_dataloader) + i
                        for key, value in loss_dict.items():
                            writer.add_scalar(f'Train/{key}', value, global_step)
                        writer.add_scalar('Train/lr', learning_rate, global_step)

                    sum_of_last_displayed_loss = 0
                    sum_of_last_displayed_loss_t_a   = 0
                    sum_of_last_displayed_loss_a_a   = 0
                    sum_of_last_displayed_loss_ta_a  = 0
                    sum_of_last_displayed_loss_ta_va = 0
                    sum_of_last_displayed_loss_tva_a = 0
                    sum_of_last_displayed_loss_tva_va = 0

                    sum_of_last_displayed_claploss_tv = 0
                    sum_of_last_displayed_claploss_ta = 0
                    sum_of_last_displayed_claploss_vv = 0
                    sum_of_last_displayed_claploss_va = 0
                    sum_of_last_displayed_claploss_av = 0
                    sum_of_last_displayed_claploss_aa = 0
            
                    sum_of_last_displayed_glm_loss = 0
                    sum_of_last_displayed_denoised_loss = 0
                    sum_of_last_displayed_visual_mt_loss = 0
                    sum_of_last_displayed_intraword_loss = 0
                    sum_of_last_displayed_router_loss = 0
                    sum_of_last_displayed_local_gate = 0
                    sum_of_last_displayed_inv_loss = 0
                    sum_of_last_displayed_inv_mask_ratio = 0
                    sum_of_last_displayed_glm_skip_ratio = 0
                    sum_of_last_displayed_glm_entropy = 0
                    sum_of_last_displayed_glm_xmodal_ratio = 0


            if args.gpu_world_size > 1:
                dist.barrier()
            
            # R2 logging at the end of epoch
            if args.vgm_mode == 'flamingo' and snr_loss_count:
                def _snr_label(s):
                    return 'clean' if s == -999 else f'{s}dB'
                snr_log_str = " | ".join([f"{_snr_label(s)}: {snr_loss_sum[s]/snr_loss_count[s]:.4f}" for s in sorted(snr_loss_sum.keys(), reverse=True)])
                LOG.log(f"Epoch [{epoch}] Per-SNR Denoise MSE: {snr_log_str}")
                # Reset for next epoch
                snr_loss_sum = {}
                snr_loss_count = {}

            # SNR-Balanced: per-SNR detection loss logging
            if snr_det_loss_count:
                def _snr_label_det(s):
                    return 'clean' if s == -999 else f'{s}dB'
                snr_det_log_str = " | ".join([f"{_snr_label_det(s)}: {snr_det_loss_sum[s]/snr_det_loss_count[s]:.4f}" for s in sorted(snr_det_loss_sum.keys(), reverse=True)])
                LOG.log(f"Epoch [{epoch}] Per-SNR Det Loss (tva_va): {snr_det_log_str}")
                if args.gpu_global_rank == 0 and writer is not None:
                    for s in snr_det_loss_sum:
                        writer.add_scalar(f'Train/det_loss_snr_{_snr_label_det(s)}', snr_det_loss_sum[s]/snr_det_loss_count[s], epoch)
                snr_det_loss_sum = {}
                snr_det_loss_count = {}

            # Decision-Level Invariance: per-SNR inv_loss logging
            if snr_inv_loss_count:
                def _snr_label_inv(s):
                    return 'clean' if s == -999 else f'{s}dB'
                snr_inv_log_str = " | ".join([f"{_snr_label_inv(s)}: {snr_inv_loss_sum[s]/snr_inv_loss_count[s]:.6f}" for s in sorted(snr_inv_loss_sum.keys(), reverse=True)])
                LOG.log(f"Epoch [{epoch}] Per-SNR Inv Loss: {snr_inv_log_str}")
                if args.gpu_global_rank == 0 and writer is not None:
                    for s in snr_inv_loss_sum:
                        writer.add_scalar(f'Train/inv_loss_snr_{_snr_label_inv(s)}', snr_inv_loss_sum[s]/snr_inv_loss_count[s], epoch)
                snr_inv_loss_sum = {}
                snr_inv_loss_count = {}

            if args.gpu_global_rank == 0:
                model_path = os.path.join(args.out_dir, "epoch{}.pth".format(epoch))
                model_save = model
                state_dict = model_save.cpu().state_dict()

                torch.save({
                    "state_dict": state_dict,
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "epoch": epoch,
                }, model_path)

                LOG.log("save model path.. {}\n".format(model_path))

                model = model.cuda()
                
                table_eval_inset  = []
                table_eval_outset = []

                headers = ["SNR", "AUC_TVA_VA", "EER_TVA_VA"]
                
                if getattr(args, 'fast_val', False):
                    fast_val_snrs = ['clean', 5, -10]
                    for snr in fast_val_snrs:
                        test_item = 'clean' if snr == 'clean' else f"{snr}dB"
                        if getattr(args, 'use_lmdb', False):
                            with shared_snr.get_lock():
                                shared_snr.value = -32768 if snr == 'clean' else int(snr)
                            curr_outset_loader = outset_val_loader
                        else:
                            curr_outset_loader = Outset_Val_dataloaders[test_item]
                        
                        desc_out = f"FastVal Outset ({test_item})"
                        Outset_AUC, Outset_EER = validation(model, curr_outset_loader, args=args, desc=desc_out)
                        
                        row_outset = [test_item] + Outset_AUC + Outset_EER
                        table_eval_outset.append(row_outset)
                        
                        if args.gpu_global_rank == 0:
                            LOG.log(f"[FastVal {test_item}] Outset AUC={Outset_AUC[0]:.4f} EER={Outset_EER[0]:.4f}")

                    if args.gpu_global_rank == 0:
                        LOG.log(f"FastVal Outset Results:\n{tabulate(table_eval_outset, headers=headers, tablefmt='fancy_grid')}")
                        LOG.log("Inset validation skipped (--fast_val)")

                        # Average AUC / EER across clean, 5dB and -10dB for TB
                        avg_outset_auc = sum(r[1] for r in table_eval_outset) / len(table_eval_outset)
                        avg_outset_eer = sum(r[2] for r in table_eval_outset) / len(table_eval_outset)
                        LOG.log(f"Avg FastVal Outset AUC={avg_outset_auc:.4f}  EER={avg_outset_eer:.4f}")

                        for test_item_key, row in zip([('clean' if snr == 'clean' else f"{snr}dB") for snr in fast_val_snrs], table_eval_outset):
                            writer.add_scalar(f'Val_Outset/AUC/{test_item_key}', row[1], epoch)
                            writer.add_scalar(f'Val_Outset/EER/{test_item_key}', row[2], epoch)
                        writer.add_scalar('Val_Outset/AUC/avg', avg_outset_auc, epoch)
                        writer.add_scalar('Val_Outset/EER/avg', avg_outset_eer, epoch)
                        writer.flush()
                else:
                    total_scenarios = len(snr_modes)
                    for i, mode in enumerate(snr_modes, 1):
                        test_item = mode if isinstance(mode, str) else f"{mode}dB"

                        if getattr(args, 'use_lmdb', False):
                            with shared_snr.get_lock():
                                shared_snr.value = -32768 if mode == "clean" else int(mode)
                            curr_inset_loader  = inset_val_loader
                            curr_outset_loader = outset_val_loader
                        else:
                            curr_inset_loader  = Inset_Val_dataloaders[test_item]
                            curr_outset_loader = Outset_Val_dataloaders[test_item]

                        if args.gpu_global_rank == 0:
                            LOG.log("Testing: {} Scenario".format(test_item))
                        
                        row_inset   = [test_item]
                        row_outset  = [test_item]

                        desc_in  = f"[{i}/{total_scenarios}] Inset ({test_item})"
                        Inset_AUC,  Inset_EER  = validation(model, curr_inset_loader, args=args, desc=desc_in)
                        row_inset.extend(Inset_AUC)
                        row_inset.extend(Inset_EER)
                        if args.gpu_global_rank == 0:
                            LOG.log(f"[{i}/{total_scenarios} {test_item}] Inset AUC={row_inset[1]:.4f} EER={row_inset[2]:.4f}")
                        
                        desc_out = f"[{i}/{total_scenarios}] Outset ({test_item})"
                        Outset_AUC, Outset_EER = validation(model, curr_outset_loader, args=args, desc=desc_out)
                        row_outset.extend(Outset_AUC)
                        row_outset.extend(Outset_EER)
                        if args.gpu_global_rank == 0:
                            LOG.log(f"[{i}/{total_scenarios} {test_item}] Outset AUC={row_outset[1]:.4f} EER={row_outset[2]:.4f}")

                        table_eval_inset.append(row_inset)
                        table_eval_outset.append(row_outset)


                    tabulate_eval_inset  = tabulate(table_eval_inset, headers=headers, tablefmt="fancy_grid")
                    tabulate_eval_outset = tabulate(table_eval_outset, headers=headers, tablefmt="fancy_grid")

                    LOG.log(f"Inset  Results:\n{tabulate_eval_inset}\n")
                    LOG.log(f"Outset Results:\n{tabulate_eval_outset}")

                    # Average AUC / EER across all SNR scenarios
                    avg_inset_auc  = sum(r[1] for r in table_eval_inset)  / len(table_eval_inset)
                    avg_inset_eer  = sum(r[2] for r in table_eval_inset)  / len(table_eval_inset)
                    avg_outset_auc = sum(r[1] for r in table_eval_outset) / len(table_eval_outset)
                    avg_outset_eer = sum(r[2] for r in table_eval_outset) / len(table_eval_outset)
                    LOG.log(f"Avg Inset  AUC={avg_inset_auc:.4f}  EER={avg_inset_eer:.4f}")
                    LOG.log(f"Avg Outset AUC={avg_outset_auc:.4f}  EER={avg_outset_eer:.4f}")

                    # TensorBoard validation logging
                    tb_keys = [mode if mode == "clean" else f"{mode}dB" for mode in snr_modes]
                    for test_item_key, row in zip(tb_keys, table_eval_inset):
                        writer.add_scalar(f'Val_Inset/AUC/{test_item_key}', row[1], epoch)
                        writer.add_scalar(f'Val_Inset/EER/{test_item_key}', row[2], epoch)
                    for test_item_key, row in zip(tb_keys, table_eval_outset):
                        writer.add_scalar(f'Val_Outset/AUC/{test_item_key}', row[1], epoch)
                        writer.add_scalar(f'Val_Outset/EER/{test_item_key}', row[2], epoch)
                    writer.add_scalar('Val_Inset/AUC/avg',  avg_inset_auc,  epoch)
                    writer.add_scalar('Val_Inset/EER/avg',  avg_inset_eer,  epoch)
                    writer.add_scalar('Val_Outset/AUC/avg', avg_outset_auc, epoch)
                    writer.add_scalar('Val_Outset/EER/avg', avg_outset_eer, epoch)
                    writer.flush()

                # Track best EER and write to best.txt
                if args.gpu_global_rank == 0:
                    try:
                        current_eer = avg_outset_eer
                        if current_eer < global_best_eer:
                            global_best_eer = current_eer
                            best_txt_path = os.path.join(args.out_dir, "best.txt")
                            with open(best_txt_path, "w") as f:
                                f.write(f"Best Epoch: {epoch}\n")
                                f.write(f"Best Avg Outset EER: {global_best_eer:.4f}\n\n")
                                f.write(f"Outset Results:\n{tabulate(table_eval_outset, headers=headers, tablefmt='fancy_grid')}\n\n")
                                if not getattr(args, 'fast_val', False):
                                    f.write(f"Inset Results:\n{tabulate(table_eval_inset, headers=headers, tablefmt='fancy_grid')}\n")
                            LOG.log(f"New best model found at epoch {epoch} with Avg Outset EER {global_best_eer:.4f}. Saved to {best_txt_path}")
                    except Exception as e:
                        LOG.log(f"Failed to write best.txt: {e}")

            scheduler.step()

            if args.gpu_world_size > 1:
                dist.barrier()

        # Close TensorBoard writer
        if writer is not None:
            writer.close()

def train_warper(args, message_queue, LOG):
    print(f"DEBUG: Inside train_warper for rank {args.gpu_local_rank}...")
    status = printer(train)(args, LOG)
    print(f"DEBUG: train finished with status {status}")
    message_queue.put(status)

def start_train(args):
    cudnn.benchmark = False
    cudnn.enabled = True
    print("DEBUG: Setting up networking...")
    if "MASTER_ADDR" in os.environ:
        master_addr = socket.gethostbyname(os.environ["MASTER_ADDR"])
        master_port = int(os.environ["MASTER_PORT"])
        log_port = master_port+1
        args.world_size = int(os.environ["WORLD_SIZE"])
        args.rank = int(os.environ["RANK"])
    else:
        master_addr = socket.gethostbyname("localhost")
        master_port = random.randint(20000, 30000)
        log_port = master_port+1
        args.world_size = 1
        args.rank = 0
    if args.gpu_num is None:
        args.gpu_num = torch.cuda.device_count()
    args.gpu_world_size = args.world_size * args.gpu_num
    print(f'Using {args.gpu_world_size} gpus in total')

    args.net_init_seed = args.seed if args.seed else random.randint(0,10000)
    print("DEBUG: Setting up bmuf...")
    if args.gpu_world_size > 1:
        args.initmethod = "tcp://{0}:{1}".format(master_addr, master_port)
        if args.use_bmuf:
            if args.gpu_world_size == 4:
                args.bmuf_alpha = 0.75
                args.bmuf_bm = 0.75
                args.bmuf_blr = 1.0
            elif args.gpu_world_size == 2:
                args.bmuf_alpha = 0.75
                args.bmuf_bm = 0.75
                args.bmuf_blr = 1.0
            elif args.gpu_world_size == 8:
                args.bmuf_alpha = 1.0
                args.bmuf_bm = 0.9
                args.bmuf_blr = 1.0
            elif args.gpu_world_size == 12:
                args.bmuf_alpha = 1.0
                args.bmuf_bm = 0.92
                args.bmuf_blr = 1.0
            elif args.gpu_world_size == 16:
                args.bmuf_alpha = 1.0
                args.bmuf_bm = 0.94
                args.bmuf_blr = 1.0
            elif args.gpu_world_size == 20:
                args.bmuf_alpha = 1.0
                args.bmuf_bm = 0.954
                args.bmuf_blr = 1.0
            elif args.gpu_world_size == 24:
                args.bmuf_alpha = 1.0
                args.bmuf_bm = 0.965
                args.bmuf_blr = 1.0
            elif args.gpu_world_size == 28:
                args.bmuf_alpha = 1.0
                args.bmuf_bm = 0.97
                args.bmuf_blr = 1.0
            elif args.gpu_world_size == 32:
                args.bmuf_alpha = 1.0
                args.bmuf_bm = 0.972
                args.bmuf_blr = 1.0
            else:
                raise Exception("gpu_world_size {}, bmuf train failed".format(args.gpu_world_size))
    
    print("DEBUG: Setting up Message server/client...")
    message = Message(master_addr, log_port, args.world_size)
    if args.rank == 0:
        print("DEBUG: Starting Message Server...")
        message.start_server()
        print("DEBUG: Message Server started.")
    else:
        print("DEBUG: Starting Message Client...")
        message.start_client()
        print("DEBUG: Message Client started.")
        
    if args.rank == 0:
        print("DEBUG: Setting log path...")
        os.makedirs(args.out_dir, exist_ok=True)
        os.makedirs(os.path.dirname(args.log_path), exist_ok=True)
        message.set_logpath(args.log_path, args.gpu_world_size)
        print("DEBUG: Log path set.")
    
    print("DEBUG: Getting log...")
    LOG = message.getlog()
    print("DEBUG: Got log.")

    log = ''
    log += get_log_header("Args Summary")
    for k in list(vars(args).keys()):
        log += "{}: {}\n".format(k, vars(args)[k])
    if args.rank == 0:
        LOG.log(log)
        try:
            with open(os.path.join(os.path.dirname(args.log_path), "train_args.txt"), "w") as f:
                f.write(log)
        except Exception as e:
            print("Failed to save train_args.txt:", e)

    log = ''
    log += get_log_header("Dataset Summary")
        

    print("DEBUG: Getting context...")
    ctx = mp.get_context('spawn')
    message_queue = ctx.Queue()

    process = []
    for gpu_local_rank in range(args.gpu_num):
        print(f"DEBUG: Spawning process for gpu_local_rank {gpu_local_rank}...")
        subargs = copy.deepcopy(args)
        subargs.gpu_local_rank = gpu_local_rank
        subargs.gpu_global_rank = subargs.rank * subargs.gpu_num + gpu_local_rank
        subargs.start_epoch = 0
        subargs.end_epoch = subargs.epochs
        p = ctx.Process(target=train_warper, args=(subargs, message_queue, LOG,))
        p.start()
        process.append(p)
        print(f"DEBUG: Process spawned for gpu_local_rank {gpu_local_rank}.")
    status = 1
    print("DEBUG: Waiting for status from message_queue...")
    for i in range(args.gpu_num):
        status = status * message_queue.get()
        if status == 0:
            LOG.log("train process failed")
            message.shutdown()
            break
    print(f"DEBUG: All statuses received. Final status: {status}")
    for p in process:
        p.join()
    if status == 1:
        LOG.log("train accomplished")
    else:
        raise Exception("train process failed")
    message.wait()
    message.shutdown()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument('--pretrain_at',  type=str, default=None, help='Path of pretrain_at model, auto detected')
    parser.add_argument('--pretrain_aa',  type=str, default=None, help='Path of pretrain_aa model, auto detected')

    parser.add_argument('--train_snrs',   type=str, default='3,6,9,0,-5,-10',  help='Index of training snr values')
    parser.add_argument('--test_snrs',    type=str, default='0,5,10', help='Index of testing snr values')

    parser.add_argument('--train_csv',    type=str, default='train')
    parser.add_argument('--eval_csv',     type=str, default='eval_seen_enroll_text.csv,eval_unseen_enroll_text.csv')
    parser.add_argument('--datalist_dir', type=str, default='./local_data/dataset_list', help='Path where the scp stored')

    parser.add_argument('--prob_addNoise',  type=float, default=0.5, help='probability of adding noise')

    parser.add_argument('--optimizer',      type=str,   default='SGD', help='SGD/ADAM')
    parser.add_argument('--lr',             type=float, default=0.001, help='Learning rate for train')
    parser.add_argument('--epochs',         type=int,   default=8, help='Number of training epochs')
    parser.add_argument('--batch_size',     type=int,   default=16, help='Max sentence number used for training and testing')
    parser.add_argument('--network',        type=str,   default='TVA_KWS_PLCL_AVmask', help='Deep learning model architecture used')
    parser.add_argument('--lr_half_epochs', type=str,   default='2,3,4,5,6,7,8,9', help='Index of training epoch to half learning rate, eg: 3,4,5,6,7')
    parser.add_argument('--seed',           type=int,   default=27863875, help='Seed for init pytorch network and dataloader')
    parser.add_argument('--net_init_seed',  type=int,   default=27863875, help='Seed for init pytorch network, especially for multigpu init')

    parser.add_argument('--display', type=int, default=10, help='display interval')
    parser.add_argument('--max_steps', type=int, default=None, help='Max training steps per epoch (useful for debugging/regression tests)')
    parser.add_argument('--profile_time', action='store_true', help='Enable step-by-step timing profiler output')
    parser.add_argument('--out_dir',  type=str, default='./train', help='Path to where the output model will be')
    parser.add_argument('--log_path', type=str, default='./train/0_train.log', help='Path to where the output log will be')
    parser.add_argument('--tb_dir',  type=str, default='./train/tb_logs', help='TensorBoard log directory')

    parser.add_argument('--use_bmuf', action='store_true')
    parser.add_argument('--gpu_num',  type=int, default=None, help='Gpu number, auto get by torch.cuda.device_count() if not set')
    parser.add_argument('--num_workers', type=int, default=2, help='Number of CPU workers for DataLoader')

    parser.add_argument('--intraWord_contrastive', type=str, default=None,
                        choices=['A', 'B'],
                        help='Intra-word phoneme contrastive: A=InfoNCE, B=Separation. None=off')
    parser.add_argument('--intraWord_weight', type=float, default=0.1,
                        help='Weight for intra-word contrastive loss')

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
                        help='Stage 2 reliability target temperature (E4R: calibrate so -10dB median in [0.4, 0.6])')

    parser.add_argument('--maxlen_text', type=int, default=40, help='maxlen_text')
    parser.add_argument('--maxlen_vide', type=int, default=50, help='maxlen_text')
    parser.add_argument('--maxlen_audi', type=int, default=100, help='maxlen_audi')

    # LMDB mode
    parser.add_argument('--use_lmdb', action='store_true', help='Use LMDB feature database instead of .npy files')
    parser.add_argument('--lmdb_dir', type=str, default='./local_data/lmdb', help='Directory containing feature-LMDB subsets')
    parser.add_argument('--avhubert_lmdb_dir', type=str, default='./local_data/lmdb_avhubert', help='Directory containing AV-HuBERT feature-LMDB subsets')

    parser.add_argument('--video_encoder', type=str, default='cnn_resnet', choices=['cnn_resnet', 'avhubert', 'avhubert_base'], help='Which video encoder architecture to use')

    parser.add_argument('--visual_multitask', type=str, default=None, choices=['phone', 'viseme'], help='Visual multi-task mode: phone or viseme')
    parser.add_argument('--visual_mt_weight', type=float, default=0.5, help='Weight for visual multi-task loss')

    # Ablation
    parser.add_argument('--video_ablation_mode', type=str, default='none',
                        choices=['none', 'zero', 'drop'],
                        help='Video ablation: none=full, zero=zero-out features, drop=truly skip video paths')


    parser.add_argument('--fast_val', action='store_true', help='During training, only validate outset clean, 5dB & -10dB (skip inset & other SNRs)')
    parser.add_argument('--lambda_denoise', type=float, default=0, help='Weight for denoise loss (default 0.01; set 0 for ablation B.3)')
    parser.add_argument('--lambda_glm', type=float, default=0.5, help='Weight for glm_loss (default 0.5; set 0 to disable gradient but still log)')
    parser.add_argument('--align_metric', type=str, default='mse',
                        choices=['mse', 'contrastive'],
                        help='GLM alignment: mse=original MSE, contrastive=phoneme-level InfoNCE (Direction A)')
    parser.add_argument('--mam_substitution', type=str, choices=['on', 'off'], default='on', help='Enable or disable MAM cross-modal substitution (Eq. 8)')
    parser.add_argument('--lambda_clap', type=float, default=0.1, help='Weight for all 6 claploss terms (default 0.1; set 0 to disable gradient but still log)')

    # SNR-Balanced Training
    parser.add_argument('--loss_balance', type=str, default='none',
                        choices=['none', 'per_condition'],
                        help='Detection loss balancing: none=standard mean, per_condition=equal weight per SNR condition')

    # Decision-Level Invariance
    parser.add_argument('--lambda_inv', type=float, default=0,
                        help='Weight for decision-level invariance loss (0=disabled, default)')
    parser.add_argument('--inv_teacher_mask', type=str, default='on',
                        choices=['on', 'off'],
                        help='Mask out samples where teacher prediction disagrees with ground truth')
    parser.add_argument('--inv_temperature', type=float, default=1.0,
                        help='Temperature for KL divergence in DLI (default 1.0)')

    args = parser.parse_args()
    
    start_train(args)

    print('finished !!!')
