import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

from transformers import BertTokenizer, BertModel
from transformers import DebertaV2Tokenizer, AutoProcessor, WhisperProcessor

from model.fadata import *
from model.cosafind import *
from model.clap_phn import ContrastiveLoss_mask, ContrastiveLossword_mask, ContrastiveLoss_mask_utt, IntraWordInfoNCE, IntraWordSeparation
from model.glm_contrastive import PhonemeContrastiveLoss
from model.transformer2 import Transformer_self, Transformer_cross, Transformer_encoder, CrossAttentionLayer, Transformer_encoder_pad, CrossModalAttention, NoiseReductionMask, MultiModalAdapter
from model.flamingo_gca import FlamingoGCA, FrameReliabilityPredictor

from library.tools.creation import *


def compute_weighted_mse_loss(audi_embedding, text_embedding):
    kernel = torch.from_numpy(np.array([0.05448868, 0.24420134, 0.40261995, 0.24420134, 0.05448868])).float().reshape(-1)
    kernel = kernel.cuda()
    half_len = len(kernel) // 2
    distance = F.mse_loss(audi_embedding, text_embedding, reduction='none').mean(dim=(1))
    distance = distance.cuda()
    distance = torch.cat([torch.zeros(half_len).cuda(), distance, torch.zeros(half_len).cuda()])
    center_indice = torch.argmax(distance)

    loss = distance[center_indice-half_len:center_indice+half_len+1] * kernel
    return sum(loss)


class Projection(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(Projection, self).__init__()
        layers = []
        layers.append(nn.LayerNorm(input_dim)) 
        layers.append(nn.Linear(input_dim, output_dim))
        layers.append(nn.Linear(output_dim, output_dim))
        layers.append(nn.SiLU())
        self.projection_block = nn.Sequential(*layers)

    def forward(self, x):
        return self.projection_block(x)

class GRUFCModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(GRUFCModel, self).__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        gru_out, _ = self.gru(x)
        gru_last_output = gru_out[:, -1, :]
        fc_out = self.fc(gru_last_output)
        return fc_out

class AudioKLDLoss(nn.Module):
    def __init__(self, temperature=1.0, reduction='batchmean'):
        super().__init__()
        self.kld = nn.KLDivLoss(reduction=reduction, log_target=False)
        self.temperature = temperature

    def forward(self, pred_emb, target_emb):

        p = F.softmax(pred_emb / self.temperature, dim=-1)
        q = F.softmax(target_emb / self.temperature, dim=-1)
        
        return self.kld(p.log(), q)

def per_condition_loss(per_sample_loss, snr_masks):
    """Per-Condition Loss Normalization (SNR-Balanced Training).

    Groups per-sample losses by their SNR condition using precomputed masks,
    averages within each group, then averages across groups equally.
    This ensures each SNR condition contributes equally to the gradient,
    regardless of its loss magnitude or sample count in the batch.

    Args:
        per_sample_loss: [B] tensor of per-sample BCE losses.
        snr_masks:       List of [B] boolean tensors for each SNR condition.
    Returns:
        Scalar loss.
    """
    if len(snr_masks) <= 1:
        # Only one condition in batch — degenerate to plain mean
        return per_sample_loss.mean()
    group_means = []
    for mask in snr_masks:
        group_means.append(per_sample_loss[mask].mean())
    return torch.stack(group_means).mean()


def gaussian_kernel(size, sigma):
        coords = torch.tensor([x - (size - 1) / 2 for x in range(size)], dtype=torch.float32)
        x, y = torch.meshgrid(coords, coords, indexing='ij')
        kernel = torch.exp(-(x**2 + y**2) / (2 * sigma**2))
        kernel = kernel / torch.sum(kernel)
        return kernel

class TVA_KWS_PLCL_AVmask(nn.Module):
    def __init__(self, embedding = 128, args=None):
        super(TVA_KWS_PLCL_AVmask, self).__init__()

        # Text Projection
        self.Text_Proj = Projection(input_dim=256, output_dim=128)

        # Video Projection
        encoder_type = getattr(args, 'video_encoder', 'cnn_resnet')
        if encoder_type == 'avhubert':
            video_dim = 1024
        elif encoder_type == 'avhubert_base':
            video_dim = 768
        else:
            video_dim = 256
        self.video_dim = video_dim
        self.Vide_Proj = Projection(input_dim=video_dim, output_dim=128)
        
        # Auido Projection
        self.Audi_ErlProj = Projection(input_dim=384, output_dim=128)
        self.Audi_QryProj = Projection(input_dim=384, output_dim=128)

        self.vgm_mode = getattr(args, 'vgm_mode', 'original') if args else 'original'
        self.loss_balance = getattr(args, 'loss_balance', 'none') if args else 'none'
        # Decision-Level Invariance (DLI)
        self.lambda_inv = getattr(args, 'lambda_inv', 0.0) if args else 0.0
        self.inv_teacher_mask = getattr(args, 'inv_teacher_mask', 'on') if args else 'on'
        self.inv_temperature = getattr(args, 'inv_temperature', 1.0) if args else 1.0
        self.gca_position = getattr(args, 'gca_position', 'pre') if args else 'pre'
        self.mam_substitution = getattr(args, 'mam_substitution', 'on') if args else 'on'
        self.align_metric = getattr(args, 'align_metric', 'mse') if args else 'mse'
        assert self.gca_position == 'pre', "gca_position='post' was cancelled (D-D aborted). Do not use."

        if self.vgm_mode == 'flamingo':
            # Flamingo GCA replaces V_CAFE + NoiseReductionMask entirely
            self.flamingo_gca = FlamingoGCA(
                audio_dim=384,
                video_dim=video_dim,
                num_heads=getattr(args, 'gca_heads', 6),
                ffw_ratio=getattr(args, 'gca_ffw_ratio', 4),
                num_layers=getattr(args, 'gca_layers', 1),
                fusion=getattr(args, 'gca_fusion', 'convex'),
                dropout=0.0,
            )
            # Stage 2: optional frame reliability predictor
            self.vgm_local_gate = getattr(args, 'vgm_local_gate', False)
            if self.vgm_local_gate:
                self.frame_reliability_predictor = FrameReliabilityPredictor(
                    audio_dim=384, hidden_dim=128
                )
                self.reliability_tau = getattr(args, 'reliability_tau', 1.0)
            # Warn if legacy-only flags are set
            if getattr(args, 'vgm_conv3', False) or getattr(args, 'vgm_gate', 'sigmoid') != 'sigmoid':
                import warnings
                warnings.warn("--vgm_conv3 and --vgm_gate are ignored in flamingo mode")
        else:
            # Legacy V_CAFE + mask-based denoise
            self.transformer_V_CAFE = CrossModalAttention(video_dim=video_dim)
            self.denoise_masking = NoiseReductionMask(
                vgm_mode=self.vgm_mode,
                gate_mode=getattr(args, 'vgm_gate', 'sigmoid') if args else 'sigmoid',
                use_conv3=getattr(args, 'vgm_conv3', False) if args else False,
            )

        self.mm_adapter = MultiModalAdapter(embed_dim=128, num_heads=1, dropout=0.0)
        # self.mm_adapter = Transformer_encoder(d_model = 128, nlayers = 2, nhead = 1, dim_feedforward = 512, dropout=0.1) # self attention

        # Multi modal feature substitution ratio
        self.ratio_replace = 0.5
        self.ratio_a2v     = [0.1, 0.2, 0.3, 0.4, 0.5]
        self.ratio_v2a     = [0.1, 0.2, 0.3, 0.4, 0.5]

        # Gussian kernel & Other Parameters
        self.kernel_size  = 5
        self.sigma        = 1.0
        self.alpha        = [0.75, 0.25]
        self.maxlen_text  = 40
        self.maxlen_vide  = 50
        self.maxlen_audi  = 100
        self.phonemes     = ["<pad>", ] + ['AA0', 'AA1', 'AA2', 'AE0', 'AE1', 'AE2', 'AH0', 'AH1', 'AH2', 'AO0', 'AO1', 'AO2', 'AW0', 'AW1', 'AW2', 'AY0', 'AY1', 'AY2', 'B', 'CH', 'D', 'DH', 'EH0', 'EH1', 'EH2', 'ER0', 'ER1', 'ER2', 'EY0', 'EY1', 'EY2', 'F', 'G', 'HH', 'IH0', 'IH1', 'IH2', 'IY0', 'IY1', 'IY2', 'JH', 'K', 'L', 'M', 'N', 'NG', 'OW0', 'OW1', 'OW2', 'OY0', 'OY1', 'OY2', 'P', 'R', 'S', 'SH', 'T', 'TH', 'UH0', 'UH1', 'UH2', 'UW', 'UW0', 'UW1', 'UW2', 'V', 'W', 'Y', 'Z', 'ZH', ' '] 
        self.p2idx        = {p: idx for idx, p in enumerate(self.phonemes)}
        self.idx2p        = {idx: p for idx, p in enumerate(self.phonemes)}
        self.rng          = np.random.default_rng(42)

        self.gaussian_kernel = gaussian_kernel(self.kernel_size, self.sigma).view(1, 1, self.kernel_size, self.kernel_size).cuda()

        # Attention Layers
        self.transformer_ta = Transformer_cross(embed_size = self.maxlen_audi, num_layers = 1, num_heads = 1, ff_hidden_size = 100, dropout = 0.1)
        self.transformer_va = Transformer_cross(embed_size = self.maxlen_audi, num_layers = 1, num_heads = 1, ff_hidden_size = 100, dropout = 0.1)
        self.transformer_aa = Transformer_cross(embed_size = self.maxlen_audi, num_layers = 1, num_heads = 1, ff_hidden_size = 100, dropout = 0.1)
        self.transformer_tv = Transformer_cross(embed_size = self.maxlen_vide, num_layers = 1, num_heads = 1, ff_hidden_size = 100, dropout = 0.1)
        self.transformer_vv = Transformer_cross(embed_size = self.maxlen_vide, num_layers = 1, num_heads = 1, ff_hidden_size = 100, dropout = 0.1)
        self.transformer_av = Transformer_cross(embed_size = self.maxlen_vide, num_layers = 1, num_heads = 1, ff_hidden_size = 100, dropout = 0.1)

        # MultiModal GRU-FC Layers
        self.gru_t_a = GRUFCModel(input_dim=self.maxlen_audi, hidden_dim=100, output_dim=100)
        self.gru_v_a = GRUFCModel(input_dim=self.maxlen_audi, hidden_dim=100, output_dim=100)
        self.gru_a_a = GRUFCModel(input_dim=self.maxlen_audi, hidden_dim=100, output_dim=100)
        self.gru_t_v = GRUFCModel(input_dim=self.maxlen_vide, hidden_dim=100, output_dim=100)
        self.gru_v_v = GRUFCModel(input_dim=self.maxlen_vide, hidden_dim=100, output_dim=100)
        self.gru_a_v = GRUFCModel(input_dim=self.maxlen_vide, hidden_dim=100, output_dim=100)

        # Classification Layers
        self.fc_t_a    = nn.Linear(100, 1)  # Text <----> Audi
        self.fc_t_v    = nn.Linear(100, 1)  # Text <----> Vide
        self.fc_a_a    = nn.Linear(100, 1)  # Audi <----> Audi
        self.fc_a_v    = nn.Linear(100, 1)  # Audi <----> Vide
        self.fc_ta_a   = nn.Linear(200, 1)  # Text + Audi <----> Audi
        self.fc_ta_v   = nn.Linear(200, 1)  # Text + Audi <----> Vide
        self.fc_ta_va  = nn.Linear(400, 1)  # Text + Audi <----> Vide + Audi
        self.fc_tva_a  = nn.Linear(300, 1)  # Text + Vide + Audi <----> Audi
        self.fc_tva_va = nn.Linear(600, 1)  # Text + Vide + Audi <----> Vide + Audi

        # Model criterions
        self.BCE_Loss    = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(1.0))  # sigmoid + BCEloss
        self.BCE_Loss_none = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(1.0), reduction='none')  # per-sample, for SNR-balanced training
        self.FCl_loss    = FocalLossweight(alpha=self.alpha, gamma=2)   # Focal Loss
        self.Contra_Loss = ContrastiveLoss_mask()   # Contrastive Loss
        self.MSE_Loss    = nn.MSELoss()
        self.KLD_Loss    = AudioKLDLoss()
        # Direction A: phoneme-level contrastive alignment
        if self.align_metric == 'contrastive':
            self.GLM_Contrastive = PhonemeContrastiveLoss(temperature=0.1)
        
        # Intra-word Contrastive Loss
        self.IntraWord_Loss_A = IntraWordInfoNCE(temperature=0.1)
        self.IntraWord_Loss_B = IntraWordSeparation(margin=0.3)
        
        # Visual Multi-Task heads
        self.visual_cls_head_phone = nn.Linear(128, len(self.phonemes))
        self.visual_cls_head_viseme = nn.Linear(128, 14)
    
    def forward(self, data, meta, fa_path, modality='ta_va', video_ablation_mode='none', return_intermediates=False):

        # === TEMP DIAGNOSTIC ===
        import os as _os
        if _os.environ.get('DEBUG_CLAP') == '1':
            def _diag(name, x):
                if x is None:
                    s = f"  {name}: None\n"
                    print(s.strip(), flush=True)
                    with open("/workspace/MISP/MISP/diagnosis_results.txt", "a") as _f:
                        _f.write(s)
                    return
                with torch.no_grad():
                    flat = x.reshape(-1, x.shape[-1]) if x.dim() > 2 else x
                    s = (f"  {name}: shape={tuple(x.shape)}, "
                         f"mean={x.mean().item():.4f}, "
                         f"std={x.std().item():.4f}, "
                         f"abs_max={x.abs().max().item():.4f}, "
                         f"nan={torch.isnan(x).any().item()}, "
                         f"zero_ratio={(x == 0).float().mean().item():.3f}, "
                         f"norm_mean={x.norm(dim=-1).mean().item():.4f}, "
                         f"per_sample_std={flat.std(dim=0).mean().item():.4f}\n")
                    print(s.strip(), flush=True)
                    with open("/workspace/MISP/MISP/diagnosis_results.txt", "a") as _f:
                        _f.write(s)

            if not hasattr(self, '_diag_count'):
                self._diag_count = 0
            if self._diag_count < 3:
                s = f"\n[CLAP_INPUT_DIAG] forward call #{self._diag_count}\n"
                print(s.strip(), flush=True)
                with open("/workspace/MISP/MISP/diagnosis_results.txt", "a") as _f:
                    _f.write(s)
        # === END TEMP DIAGNOSTIC ===

        claploss_tv = torch.tensor(0.0)
        claploss_ta = torch.tensor(0.0)
        claploss_vv = torch.tensor(0.0)
        claploss_va = torch.tensor(0.0)
        claploss_av = torch.tensor(0.0)
        claploss_aa = torch.tensor(0.0)

        loss_t_a = torch.tensor(0.0)
        loss_a_a = torch.tensor(0.0)
        loss_ta_a = torch.tensor(0.0)
        loss_ta_va = torch.tensor(0.0)
        loss_tva_a = torch.tensor(0.0)
        loss_tva_va = torch.tensor(0.0)

        glm_loss = torch.tensor(0.0)
        denoised_loss = torch.tensor(0.0)
        visual_mt_loss = torch.tensor(0.0)
        intraword_loss = torch.tensor(0.0, device=data['anc_audi_mask'].device, requires_grad=True)
        inv_loss = torch.tensor(0.0)
        inv_teacher_mask_ratio = torch.tensor(1.0)
        per_sample_kl = None
        glm_skip_ratio = torch.tensor(0.0)
        glm_entropy = torch.tensor(0.0)
        glm_xmodal_ratio = torch.tensor(0.0)

        assert modality in ['t_a', 'a_a', 'ta_a', 'ta_va', 'tva_a', 'tva_va']

        anc_audi_fea  = data['anc_audi_fea'] if modality in ['a_a', 'ta_a', 'ta_va', 'tva_a', 'tva_va'] else None
        anc_audi_mask = data['anc_audi_mask']
        com_audi_fea  = data['com_audi_fea'] if modality in ['t_a', 'a_a', 'ta_a', 'ta_va', 'tva_a', 'tva_va'] else None
        com_audi_mask = data['com_audi_mask']
        anc_vide_fea  = data['anc_vide_fea'] if modality in ['tva_a', 'tva_va'] else None
        anc_vide_mask = data['anc_vide_mask']
        com_vide_fea  = data['com_vide_fea'] if modality in ['ta_va', 'tva_va'] else None
        com_vide_mask = data['com_vide_mask']
        
        anc_phn_list  = data['anc_phn_list']
        anc_text_fea  = data['anc_text_fea'] if modality in ['t_a', 'ta_a', 'ta_va', 'tva_a', 'tva_va'] else None
        anc_text_mask = data['anc_text_mask']
        
        com_phn_list  = data['com_phn_list'] if self.training else None
        com_text_fea  = data['com_text_fea'] if self.training else None
        com_text_mask = data['com_text_mask'] if self.training else None

        anc_fa_path   = fa_path['anc_fa_path']
        com_fa_path   = fa_path['com_fa_path']
        
        label         = meta['label']

        B, _, _ = com_audi_fea.shape

        if video_ablation_mode == 'zero':
            if anc_vide_fea is not None:
                anc_vide_fea = anc_vide_fea.clone()
                anc_vide_fea.zero_()
            if com_vide_fea is not None:
                com_vide_fea = com_vide_fea.clone()
                com_vide_fea.zero_()

        # Set None-speech segments to 0
        if anc_audi_fea != None:
            anc_audi_fea = anc_audi_fea * anc_audi_mask
        if com_audi_fea != None:
            com_audi_fea = com_audi_fea * com_audi_mask

        intermediates = {}
        if return_intermediates:
            intermediates['raw_384'] = com_audi_fea.clone() if com_audi_fea is not None else None
            if 'clean_com_audi_fea' in data:
                intermediates['clean_384'] = data['clean_com_audi_fea'] * com_audi_mask
            else:
                intermediates['clean_384'] = None
            intermediates['mask'] = com_audi_mask


        ########################### Denoise Module Begin ############################
        router_loss = torch.tensor(0.0)
        per_sample_denoise_loss = None
        r_hat = None
        local_gate = None

        if modality in ['ta_va', 'tva_va'] and video_ablation_mode != 'drop':
            if self.vgm_mode == 'flamingo':
                # --- Flamingo GCA (pre): fully vectorized, no per-frame loop ---
                local_gate = None
                if getattr(self, 'vgm_local_gate', False):
                    # Stage 2: predict per-frame reliability
                    r_hat = self.frame_reliability_predictor(com_audi_fea)
                    local_gate = self.frame_reliability_predictor.compute_gate(r_hat)  # [B, T_a, 1]

                com_audi_fea = self.flamingo_gca(
                    com_audi_fea, com_vide_fea,
                    com_audi_mask, com_vide_mask,
                    local_gate=local_gate,
                )
            else:
                # --- Legacy V_CAFE + mask denoise (original / fixed) ---
                denoised_audi_fea = []
                for i in range(B):
                    visual_context = []

                    len_audi = com_audi_mask[i].sum(dim=0)
                    len_vide = com_vide_mask[i].sum(dim=0)
                    f_audio = com_audi_fea[i, :int(len_audi), :]
                    f_video = com_vide_fea[i, :int(len_vide), :]

                    for t in range(int(len_audi)):
                        visual_context.append(self.transformer_V_CAFE(f_audio[t, :], f_video))

                    visual_context_batch = torch.stack(visual_context, dim=0)
                    denoised_audio = self.denoise_masking(visual_context_batch, f_audio)
                    denoised_audio = F.pad(denoised_audio, (0, 0, 0, self.maxlen_audi - denoised_audio.size(0)), "constant", 0)
                    denoised_audi_fea.append(denoised_audio)

                com_audi_fea = torch.stack(denoised_audi_fea, dim=0)

        if return_intermediates:
            intermediates['gca_384'] = com_audi_fea.clone() if com_audi_fea is not None else None

        if self.training and modality in ['ta_va', 'tva_va'] and video_ablation_mode != 'drop':
            clean_com_audi_fea = data['clean_com_audi_fea'] * com_audi_mask
            # Explicit 3-way denoise loss routing (fixes legacy bug where
            # flamingo would silently fall into KLD)
            if self.vgm_mode == 'original':
                denoised_loss = self.KLD_Loss(com_audi_fea, clean_com_audi_fea)
            else:  # 'fixed' or 'flamingo' → MSE
                denoised_loss = self.MSE_Loss(com_audi_fea, clean_com_audi_fea)
                if self.vgm_mode == 'flamingo':
                    # R2: Compute per-sample MSE (mean over valid frames * features)
                    raw_mse = F.mse_loss(com_audi_fea, clean_com_audi_fea, reduction='none')
                    valid_frames = com_audi_mask.sum(dim=(1, 2)).clamp(min=1e-8)
                    per_sample_denoise_loss = (raw_mse * com_audi_mask).sum(dim=(1, 2)) / (valid_frames * raw_mse.shape[-1])

            # Stage 2 router loss
            if self.vgm_mode == 'flamingo' and getattr(self, 'vgm_local_gate', False):
                r_target = FrameReliabilityPredictor.compute_target(
                    data['com_audi_fea'] * com_audi_mask,  # noisy (original input)
                    clean_com_audi_fea,
                    com_audi_mask,
                    tau=self.reliability_tau,
                )
                router_loss = FrameReliabilityPredictor.compute_loss(
                    r_hat, r_target, com_audi_mask
                )
        ############################ Denoise Module End #############################


        #############################################################################
        ########################### Adapter Module Begin ############################

        # Text Enroll & Query
        if anc_text_fea != None:
            anc_text = self.Text_Proj(anc_text_fea)

        if com_text_fea != None:
            com_text = self.Text_Proj(com_text_fea)

        # Audio Enroll
        if anc_audi_fea != None:
            anc_audi = self.Audi_ErlProj(anc_audi_fea)

        # Video Query
        if com_vide_fea != None and video_ablation_mode != 'drop':
            com_vide = self.Vide_Proj(com_vide_fea)

        # Video Enroll
        if anc_vide_fea != None and video_ablation_mode != 'drop':
            anc_vide = self.Vide_Proj(anc_vide_fea) 

        # Audio Query
        if com_audi_fea != None:
            com_audi = self.Audi_QryProj(com_audi_fea)
            
        if return_intermediates:
            intermediates['proj_noisy_128'] = self.Audi_QryProj(intermediates['raw_384']) * com_audi_mask if intermediates['raw_384'] is not None else None
            intermediates['proj_clean_128'] = self.Audi_QryProj(intermediates['clean_384']) * com_audi_mask if intermediates['clean_384'] is not None else None
            intermediates['proj_gca_128'] = com_audi.clone() * com_audi_mask if com_audi is not None else None

        # Multi Modal Feature Substitution
        if self.training and video_ablation_mode != 'drop':
            lens_anc_vide, lens_anc_audi, lens_com_vide, lens_com_audi = anc_vide_mask.sum(dim=1), anc_audi_mask.sum(dim=1), com_vide_mask.sum(dim=1), com_audi_mask.sum(dim=1)
            gods_choice = self.rng.random(1)[0]
            if gods_choice > 0.5:       # Replacing Video with Audio
                new_anc_vide = anc_vide.clone()
                new_com_vide = com_vide.clone()
                glm_loss_anc = torch.tensor(0.0)
                glm_loss_com = torch.tensor(0.0)
                for b in range(B):
                    tmp_choice = self.rng.random(1)[0]
                    if tmp_choice > self.ratio_replace:
                        continue
                    ratio_v2a = self.rng.choice(self.ratio_v2a)
                    anc_replace_num = max(int(lens_anc_vide[b] * ratio_v2a), 1)
                    com_replace_num = max(int(lens_com_vide[b] * ratio_v2a), 1)

                    anc_replace_indices = self.rng.integers(low=0, high=int(lens_anc_vide[b])-1, size=anc_replace_num)
                    com_replace_indices = self.rng.integers(low=0, high=int(lens_com_vide[b])-1, size=com_replace_num)

                    if self.mam_substitution == 'off':
                        continue

                    for anc_idx in anc_replace_indices:
                        idx = min(torch.ceil( (anc_idx * lens_anc_audi[b]) / lens_anc_vide[b] ), self.maxlen_audi)
                        replacement_frame = anc_audi[b, int(idx)]
                        new_anc_vide[b, anc_idx] = replacement_frame

                    for com_idx in com_replace_indices:
                        idx = min(torch.ceil( (com_idx * lens_com_audi[b]) / lens_com_vide[b] ), self.maxlen_audi)
                        replacement_frame = com_audi[b, int(idx)]
                        new_com_vide[b, com_idx] = replacement_frame
                # Adapter
                new_anc_vide = self.mm_adapter(new_anc_vide)
                new_com_vide = self.mm_adapter(new_com_vide)

                # Collapse
                anc_fa_out = exat_pooled_fea(new_anc_vide, anc_vide_mask, anc_fa_path, anc_phn_list, anc_text, anc_text_mask)
                com_fa_out = exat_pooled_fea(new_com_vide, com_vide_mask, com_fa_path, com_phn_list, com_text, com_text_mask)  

                if self.align_metric == 'contrastive':
                    # Direction A: collect BOTH modalities for cross-modal contrastive
                    all_phn_fea = []
                    all_phn_labels = []
                    all_modality_ids = []
                    # Video side (substituted) -> label 1
                    if anc_fa_out != 1:
                        all_phn_fea.append(anc_fa_out[0])
                        all_phn_labels.append(anc_fa_out[1])
                        all_modality_ids.append(torch.full_like(anc_fa_out[1], 1))
                    if com_fa_out != 1:
                        all_phn_fea.append(com_fa_out[0])
                        all_phn_labels.append(com_fa_out[1])
                        all_modality_ids.append(torch.full_like(com_fa_out[1], 1))
                    # Audio side (non-substituted) — extra pooling call for cross-modal positives -> label 0
                    anc_audi_fa = exat_pooled_fea(anc_audi, anc_audi_mask, anc_fa_path, anc_phn_list, anc_text, anc_text_mask)
                    if anc_audi_fa != 1:
                        all_phn_fea.append(anc_audi_fa[0])
                        all_phn_labels.append(anc_audi_fa[1])
                        all_modality_ids.append(torch.full_like(anc_audi_fa[1], 0))
                    com_audi_fa = exat_pooled_fea(com_audi, com_audi_mask, com_fa_path, com_phn_list, com_text, com_text_mask)
                    if com_audi_fa != 1:
                        all_phn_fea.append(com_audi_fa[0])
                        all_phn_labels.append(com_audi_fa[1])
                        all_modality_ids.append(torch.full_like(com_audi_fa[1], 0))
                else:  # MSE mode — unchanged
                    if anc_fa_out != 1:
                        new_anc_vide_phn_fea, new_anc_phn_list, new_anc_text_phn_fea = anc_fa_out
                        glm_loss_anc = self.MSE_Loss(new_anc_vide_phn_fea, new_anc_text_phn_fea)
                    if com_fa_out != 1:
                        new_com_vide_phn_fea, new_com_phn_list, new_com_text_phn_fea = com_fa_out
                        glm_loss_com = self.MSE_Loss(new_com_vide_phn_fea, new_com_text_phn_fea)

            else:                       # Replacing Audio with Video
                new_anc_audi = anc_audi.clone()
                new_com_audi = com_audi.clone()
                glm_loss_anc = torch.tensor(0.0)
                glm_loss_com = torch.tensor(0.0)
                for b in range(B):
                    tmp_choice = self.rng.random(1)[0]
                    if tmp_choice > self.ratio_replace:
                        continue
                    ratio_a2v = self.rng.choice(self.ratio_a2v)
                    anc_replace_num = int(lens_anc_audi[b] * ratio_a2v)
                    com_replace_num = int(lens_com_audi[b] * ratio_a2v)

                    anc_replace_indices = self.rng.integers(low=0, high=int(lens_anc_audi[b]), size=anc_replace_num)
                    com_replace_indices = self.rng.integers(low=0, high=int(lens_com_audi[b]), size=com_replace_num)

                    if self.mam_substitution == 'off':
                        continue

                    for anc_idx in anc_replace_indices:
                        idx = min(torch.ceil( (anc_idx * lens_anc_vide[b]) / lens_anc_audi[b] ), self.maxlen_vide-1)
                        replacement_frame = anc_vide[b, int(idx)]
                        new_anc_audi[b, anc_idx] = replacement_frame

                    for com_idx in com_replace_indices:
                        idx = min(torch.ceil( (com_idx * lens_com_vide[b]) / lens_com_audi[b] ), self.maxlen_vide-1)
                        replacement_frame = com_vide[b, int(idx)]
                        new_com_audi[b, com_idx] = replacement_frame

                # Adapter
                new_anc_audi = self.mm_adapter(new_anc_audi)
                new_com_audi = self.mm_adapter(new_com_audi)

                anc_fa_out = exat_pooled_fea(new_anc_audi, anc_audi_mask, anc_fa_path, anc_phn_list, anc_text, anc_text_mask)
                com_fa_out = exat_pooled_fea(new_com_audi, com_audi_mask, com_fa_path, com_phn_list, com_text, com_text_mask)  

                if self.align_metric == 'contrastive':
                    # Direction A: collect BOTH modalities for cross-modal contrastive
                    all_phn_fea = []
                    all_phn_labels = []
                    all_modality_ids = []
                    # Audio side (substituted) -> label 0
                    if anc_fa_out != 1:
                        all_phn_fea.append(anc_fa_out[0])
                        all_phn_labels.append(anc_fa_out[1])
                        all_modality_ids.append(torch.full_like(anc_fa_out[1], 0))
                    if com_fa_out != 1:
                        all_phn_fea.append(com_fa_out[0])
                        all_phn_labels.append(com_fa_out[1])
                        all_modality_ids.append(torch.full_like(com_fa_out[1], 0))
                    # Video side (non-substituted) — extra pooling call for cross-modal positives -> label 1
                    anc_vide_fa = exat_pooled_fea(anc_vide, anc_vide_mask, anc_fa_path, anc_phn_list, anc_text, anc_text_mask)
                    if anc_vide_fa != 1:
                        all_phn_fea.append(anc_vide_fa[0])
                        all_phn_labels.append(anc_vide_fa[1])
                        all_modality_ids.append(torch.full_like(anc_vide_fa[1], 1))
                    com_vide_fa = exat_pooled_fea(com_vide, com_vide_mask, com_fa_path, com_phn_list, com_text, com_text_mask)
                    if com_vide_fa != 1:
                        all_phn_fea.append(com_vide_fa[0])
                        all_phn_labels.append(com_vide_fa[1])
                        all_modality_ids.append(torch.full_like(com_vide_fa[1], 1))
                else:  # MSE mode — unchanged
                    if anc_fa_out != 1:
                        new_anc_audi_phn_fea, new_anc_phn_list, new_anc_text_phn_fea = anc_fa_out
                        glm_loss_anc = self.MSE_Loss(new_anc_audi_phn_fea, new_anc_text_phn_fea)
                    if com_fa_out != 1:
                        new_com_audi_phn_fea, new_com_phn_list, new_com_text_phn_fea = com_fa_out
                        glm_loss_com = self.MSE_Loss(new_com_audi_phn_fea, new_com_text_phn_fea)

            if self.align_metric == 'contrastive':
                if len(all_phn_fea) > 0:
                    combined_fea = torch.cat(all_phn_fea, dim=0)
                    combined_labels = torch.cat(all_phn_labels, dim=0).to(combined_fea.device)
                    combined_modality = torch.cat(all_modality_ids, dim=0).to(combined_fea.device)
                    glm_loss, _skip, _ent, _xratio = self.GLM_Contrastive(combined_fea, combined_labels, combined_modality)
                    glm_skip_ratio = torch.tensor(_skip)
                    glm_entropy = torch.tensor(_ent)
                    glm_xmodal_ratio = torch.tensor(_xratio)
                else:
                    glm_loss = torch.tensor(0.0)
            else:
                glm_loss = glm_loss_anc + glm_loss_com


        # if anc_text_fea != None:
            # anc_text = self.mm_adapter(anc_text)
        if anc_audi_fea != None:
            anc_audi = self.mm_adapter(anc_audi)
        if com_audi_fea != None:
            if return_intermediates:
                # Capture MAM before random replacement messes it up in training, or capture it natively in eval
                intermediates['mam_noisy_128'] = self.mm_adapter(intermediates['proj_noisy_128']) * com_audi_mask if intermediates['proj_noisy_128'] is not None else None
                intermediates['mam_clean_128'] = self.mm_adapter(intermediates['proj_clean_128']) * com_audi_mask if intermediates['proj_clean_128'] is not None else None

            com_audi = self.mm_adapter(com_audi)
            
            if return_intermediates:
                intermediates['mam_gca_128'] = com_audi.clone() * com_audi_mask if com_audi is not None else None
                
        if com_vide_fea != None and video_ablation_mode != 'drop':
            com_vide = self.mm_adapter(com_vide)
        if anc_vide_fea != None and video_ablation_mode != 'drop':
            anc_vide = self.mm_adapter(anc_vide)


        ########################### Adapter Module Ended ############################
        #############################################################################

        if self.training and getattr(self, 'visual_multitask', None) is not None and video_ablation_mode != 'drop':
            head = self.visual_cls_head_phone if self.visual_multitask == 'phone' else self.visual_cls_head_viseme
            
            def stack_frame_labels(fa_paths, seq_len, device):
                labels = []
                for b in range(len(fa_paths)):
                    lbl = extract_frame_phone_labels(fa_paths[b], seq_len, target=self.visual_multitask)
                    labels.append(lbl)
                return torch.stack(labels).to(device)

            n = 0
            mt_loss_val = 0.0
            
            # com_vide
            if com_vide_fea is not None:
                logits_com = head(com_vide)
                labels_com = stack_frame_labels(com_fa_path, com_vide.shape[1], com_vide.device)
                mt_loss_val = mt_loss_val + F.cross_entropy(logits_com.reshape(-1, logits_com.shape[-1]), labels_com.reshape(-1), ignore_index=0)
                n += 1
            
            # anc_vide ← 新增,這才是 vv/va collapse 的對象
            if anc_vide_fea is not None:
                logits_anc = head(anc_vide)
                labels_anc = stack_frame_labels(anc_fa_path, anc_vide.shape[1], anc_vide.device)
                mt_loss_val = mt_loss_val + F.cross_entropy(logits_anc.reshape(-1, logits_anc.shape[-1]), labels_anc.reshape(-1), ignore_index=0)
                n += 1
                
            if n > 0:
                visual_mt_loss = mt_loss_val / n

        if self.training and video_ablation_mode != 'drop':
            ######################### Contrastive Learning between [ Enroll Text <----> Query Video ] ############################
            tv_ave_fea = tv_exatphone_pool(com_vide, com_vide_mask, com_fa_path, anc_phn_list, anc_text, anc_text_mask) 
            if tv_ave_fea != 1:
                com_phn_vide_embd_tv, tv_phn_list, anc_phn_text_embd_tv, length_1 = tv_ave_fea
                if _os.environ.get('DEBUG_CLAP') == '1' and getattr(self, '_diag_count', 3) < 3:
                    _diag('tv_vide', com_phn_vide_embd_tv)
                    _diag('tv_text', anc_phn_text_embd_tv)
                claploss_tv = self.Contra_Loss(com_phn_vide_embd_tv, anc_phn_text_embd_tv, tv_phn_list)

            ######################### Contrastive Learning between [ Enroll Vodeo <----> Query Audio ] ###########################
            vv_ave_fea = vv_exatphone_pool(anc_vide, anc_vide_mask, anc_fa_path, com_vide, com_vide_mask, com_fa_path, label) 
            if vv_ave_fea != 1:
                anc_phn_vide_embd_vv, vv_phn_list, com_phn_vide_embd_vv, length_1, vv_word_group = vv_ave_fea
                if _os.environ.get('DEBUG_CLAP') == '1' and getattr(self, '_diag_count', 3) < 3:
                    _diag('vv_vide_q', anc_phn_vide_embd_vv)
                    _diag('vv_vide_e', com_phn_vide_embd_vv)
                claploss_vv = self.Contra_Loss(anc_phn_vide_embd_vv, com_phn_vide_embd_vv, vv_phn_list)
                
                mode = getattr(self, 'intraWord_mode', None)
                if mode == 'A':
                    intraword_loss = self.IntraWord_Loss_A(anc_phn_vide_embd_vv, vv_phn_list, vv_word_group)
                elif mode == 'B':
                    intraword_loss = self.IntraWord_Loss_B(anc_phn_vide_embd_vv, vv_phn_list, vv_word_group)

            ######################### Contrastive Learning between [ Enroll Vodeo <----> Query Audio ] ###########################
            va_ave_fea = va_exatphone_pool(anc_vide, anc_vide_mask, anc_fa_path, com_audi, com_audi_mask, com_fa_path, label) 
            if va_ave_fea != 1:
                anc_phn_vide_embd_va, va_phn_list, com_phn_audi_embd_va, length_1, _ = va_ave_fea
                if _os.environ.get('DEBUG_CLAP') == '1' and getattr(self, '_diag_count', 3) < 3:
                    _diag('va_vide', anc_phn_vide_embd_va)
                    _diag('va_audi', com_phn_audi_embd_va)
                claploss_va = self.Contra_Loss(anc_phn_vide_embd_va, com_phn_audi_embd_va, va_phn_list)

            ######################### Contrastive Learning between [ Enroll Audio <----> Query Video ] ###########################
            av_ave_fea = va_exatphone_pool(anc_audi, anc_audi_mask, anc_fa_path, com_vide, com_vide_mask, com_fa_path, label) 
            if av_ave_fea != 1:
                anc_phn_audi_embd_av, av_phn_list, com_phn_vide_embd_av, length_1, _ = av_ave_fea
                if _os.environ.get('DEBUG_CLAP') == '1' and getattr(self, '_diag_count', 3) < 3:
                    _diag('av_audi', anc_phn_audi_embd_av)
                    _diag('av_vide', com_phn_vide_embd_av)
                claploss_av = self.Contra_Loss(anc_phn_audi_embd_av, com_phn_vide_embd_av, av_phn_list)

        if self.training:
            ######################### Contrastive Learning between [ Enroll Text <----> Query Audio ] ############################
            ta_ave_fea = ta_exatphone_pool(com_audi, com_audi_mask, com_fa_path, anc_phn_list, anc_text, anc_text_mask) 
            if ta_ave_fea != 1:
                com_phn_audi_embd_ta, ta_phn_list, anc_phn_text_embd_ta, length_1 = ta_ave_fea
                if _os.environ.get('DEBUG_CLAP') == '1' and getattr(self, '_diag_count', 3) < 3:
                    _diag('ta_audi', com_phn_audi_embd_ta)
                    _diag('ta_text', anc_phn_text_embd_ta)
                claploss_ta = self.Contra_Loss(com_phn_audi_embd_ta, anc_phn_text_embd_ta, ta_phn_list)

            ######################### Contrastive Learning between [ Enroll Audio <----> Query Audio ] ###########################
            aa_ave_fea = aa_exatphone_pool(anc_audi, anc_audi_mask, anc_fa_path, com_audi, com_audi_mask, com_fa_path, label) 
            if aa_ave_fea != 1:
                anc_phn_audi_embd_aa, aa_phn_list, com_phn_audi_embd_aa, length_1 = aa_ave_fea
                if _os.environ.get('DEBUG_CLAP') == '1' and getattr(self, '_diag_count', 3) < 3:
                    _diag('aa_audi_q', anc_phn_audi_embd_aa)
                    _diag('aa_audi_e', com_phn_audi_embd_aa)
                claploss_aa = self.Contra_Loss(anc_phn_audi_embd_aa, com_phn_audi_embd_aa, aa_phn_list)
            
            if _os.environ.get('DEBUG_CLAP') == '1':
                self._diag_count = getattr(self, '_diag_count', 3) + 1


        ###############################################################################################################################
        ##################################################| Later Fusion Module Begin |################################################
        ###############################################################################################################################
        tv_upsample_list = []
        ta_upsample_list = []
        vv_upsample_list = []
        va_upsample_list = []
        av_upsample_list = []
        aa_upsample_list = []

        # A attention
        if com_audi_fea != None:
            ######################### Attention between [ Enroll Text <----> Query Audio ] ###########################
            if anc_text_fea != None:
                ta_cosine_sim_matrix = calculate_cross(anc_text, com_audi, anc_text_mask, com_audi_mask)
                ta_cosine_sim_matrix = ta_cosine_sim_matrix.unsqueeze(1)
                for i in range(B):
                    len_anc = anc_text_mask[i].sum()
                    len_com = com_audi_mask[i].sum()
                    cosine_sim_matrix_tmp = ta_cosine_sim_matrix[i, 0, :int(len_anc), :int(len_com)].unsqueeze(0).unsqueeze(1)
                    upsampled_tensor = F.interpolate(cosine_sim_matrix_tmp, size=(self.maxlen_text, self.maxlen_audi), mode='bilinear', align_corners=True)
                    smoothed_tensor = F.conv2d(upsampled_tensor, self.gaussian_kernel, padding=self.kernel_size // 2).squeeze(0)
                    ta_upsample_list.append(smoothed_tensor)

                ta_anchor_speech = pad_sequence(ta_upsample_list, batch_first=True, padding_value=0.0).squeeze(1)
                ta_max_corss_speech = ta_anchor_speech.max(dim = 1).values.unsqueeze(1)
                pattern_ta = self.transformer_ta(ta_anchor_speech, ta_anchor_speech, ta_max_corss_speech)
                embd_t_a = self.gru_t_a(pattern_ta)

            ######################### Attention between [ Enroll Video <----> Query Audio ] ###########################
            if anc_vide_fea != None and video_ablation_mode != 'drop':
                va_cosine_sim_matrix = calculate_cross(anc_vide, com_audi, anc_vide_mask, com_audi_mask)
                va_cosine_sim_matrix = va_cosine_sim_matrix.unsqueeze(1)
                for i in range(B):
                    len_anc = anc_vide_mask[i].sum()
                    len_com = com_audi_mask[i].sum()
                    cosine_sim_matrix_tmp = va_cosine_sim_matrix[i, 0, :int(len_anc), :int(len_com)].unsqueeze(0).unsqueeze(1)
                    upsampled_tensor = F.interpolate(cosine_sim_matrix_tmp, size=(self.maxlen_vide, self.maxlen_audi), mode='bilinear', align_corners=True)
                    smoothed_tensor = F.conv2d(upsampled_tensor, self.gaussian_kernel, padding=self.kernel_size // 2).squeeze(0)
                    va_upsample_list.append(smoothed_tensor)

                va_anchor_speech = pad_sequence(va_upsample_list, batch_first=True, padding_value=0.0).squeeze(1)
                va_max_corss_speech = va_anchor_speech.max(dim = 1).values.unsqueeze(1)
                pattern_va = self.transformer_va(va_anchor_speech, va_anchor_speech, va_max_corss_speech)
                embd_v_a = self.gru_v_a(pattern_va)
            elif video_ablation_mode == 'drop':
                embd_v_a = torch.zeros(B, 100, device=com_audi_fea.device)

            ######################### Attention between [ Enroll Audio <----> Query Audio ] ###########################
            if anc_audi_fea != None:
                aa_cosine_sim_matrix = calculate_cross(anc_audi, com_audi, anc_audi_mask, com_audi_mask)
                aa_cosine_sim_matrix = aa_cosine_sim_matrix.unsqueeze(1)
                for i in range(B):
                    len_anc = anc_audi_mask[i].sum()
                    len_com = com_audi_mask[i].sum()
                    cosine_sim_matrix_tmp = aa_cosine_sim_matrix[i, 0, :int(len_anc), :int(len_com)].unsqueeze(0).unsqueeze(1)
                    upsampled_tensor = F.interpolate(cosine_sim_matrix_tmp, size=(self.maxlen_audi, self.maxlen_audi), mode='bilinear', align_corners=True)
                    smoothed_tensor = F.conv2d(upsampled_tensor, self.gaussian_kernel, padding=self.kernel_size // 2).squeeze(0)
                    aa_upsample_list.append(smoothed_tensor)

                aa_anchor_speech = pad_sequence(aa_upsample_list, batch_first=True, padding_value=0.0).squeeze(1)
                aa_max_corss_speech = aa_anchor_speech.max(dim = 1).values.unsqueeze(1)
                pattern_aa = self.transformer_aa(aa_anchor_speech, aa_anchor_speech, aa_max_corss_speech)
                embd_a_a = self.gru_a_a(pattern_aa)

        # V attention
        if com_vide_fea != None and video_ablation_mode != 'drop':
            ######################### Attention between [ Enroll Text <----> Query Video ] ###########################
            if anc_text_fea != None:
                tv_cosine_sim_matrix = calculate_cross(anc_text, com_vide, anc_text_mask, com_vide_mask)
                tv_cosine_sim_matrix = tv_cosine_sim_matrix.unsqueeze(1)
                for i in range(B):
                    len_anc = anc_text_mask[i].sum()
                    len_com = com_vide_mask[i].sum()
                    cosine_sim_matrix_tmp = tv_cosine_sim_matrix[i, 0, :int(len_anc), :int(len_com)].unsqueeze(0).unsqueeze(1)
                    upsampled_tensor = F.interpolate(cosine_sim_matrix_tmp, size=(self.maxlen_text, self.maxlen_vide), mode='bilinear', align_corners=True)
                    smoothed_tensor = F.conv2d(upsampled_tensor, self.gaussian_kernel, padding=self.kernel_size // 2).squeeze(0)
                    tv_upsample_list.append(smoothed_tensor)

                tv_anchor_speech = pad_sequence(tv_upsample_list, batch_first=True, padding_value=0.0).squeeze(1)
                tv_max_corss_speech = tv_anchor_speech.max(dim = 1).values.unsqueeze(1)
                pattern_tv = self.transformer_tv(tv_anchor_speech, tv_anchor_speech, tv_max_corss_speech)
                embd_t_v = self.gru_t_v(pattern_tv)

            ######################### Attention between [ Enroll Video <----> Query Vide ] ###########################
            if anc_vide_fea != None:
                vv_cosine_sim_matrix = calculate_cross(anc_vide, com_vide, anc_vide_mask, com_vide_mask)
                vv_cosine_sim_matrix = vv_cosine_sim_matrix.unsqueeze(1)
                for i in range(B):
                    len_anc = anc_vide_mask[i].sum()
                    len_com = com_vide_mask[i].sum()
                    cosine_sim_matrix_tmp = vv_cosine_sim_matrix[i, 0, :int(len_anc), :int(len_com)].unsqueeze(0).unsqueeze(1)
                    upsampled_tensor = F.interpolate(cosine_sim_matrix_tmp, size=(self.maxlen_vide, self.maxlen_vide), mode='bilinear', align_corners=True)
                    smoothed_tensor = F.conv2d(upsampled_tensor, self.gaussian_kernel, padding=self.kernel_size // 2).squeeze(0)
                    vv_upsample_list.append(smoothed_tensor)

                vv_anchor_speech = pad_sequence(vv_upsample_list, batch_first=True, padding_value=0.0).squeeze(1)
                vv_max_corss_speech = vv_anchor_speech.max(dim = 1).values.unsqueeze(1)
                pattern_vv = self.transformer_vv(vv_anchor_speech, vv_anchor_speech, vv_max_corss_speech)
                embd_v_v = self.gru_v_v(pattern_vv)

            ######################### Attention between [ Enroll Audio <----> Query Vide ] ###########################
            if anc_audi_fea != None:
                av_cosine_sim_matrix = calculate_cross(anc_audi, com_vide, anc_audi_mask, com_vide_mask)
                av_cosine_sim_matrix = av_cosine_sim_matrix.unsqueeze(1)
                for i in range(B):
                    len_anc = anc_audi_mask[i].sum()
                    len_com = com_vide_mask[i].sum()
                    cosine_sim_matrix_tmp = av_cosine_sim_matrix[i, 0, :int(len_anc), :int(len_com)].unsqueeze(0).unsqueeze(1)
                    upsampled_tensor = F.interpolate(cosine_sim_matrix_tmp, size=(self.maxlen_audi, self.maxlen_vide), mode='bilinear', align_corners=True)
                    smoothed_tensor = F.conv2d(upsampled_tensor, self.gaussian_kernel, padding=self.kernel_size // 2).squeeze(0)
                    av_upsample_list.append(smoothed_tensor)

                av_anchor_speech = pad_sequence(av_upsample_list, batch_first=True, padding_value=0.0).squeeze(1)
                av_max_corss_speech = av_anchor_speech.max(dim = 1).values.unsqueeze(1)
                pattern_av = self.transformer_av(av_anchor_speech, av_anchor_speech, av_max_corss_speech)
                embd_a_v = self.gru_a_v(pattern_av)
        elif video_ablation_mode == 'drop':
            device = com_audi_fea.device if com_audi_fea is not None else (anc_audi_fea.device if anc_audi_fea is not None else torch.device('cuda'))
            embd_t_v = torch.zeros(B, 100, device=device)
            embd_v_v = torch.zeros(B, 100, device=device)
            embd_a_v = torch.zeros(B, 100, device=device)

        if self.training: 

            label = label.unsqueeze(-1).float()
            snr_used = meta.get('snr_used', None)
            _use_balance = (self.loss_balance == 'per_condition' and snr_used is not None)
            snr_masks = []
            if _use_balance:
                for snr_val in snr_used.unique():
                    snr_masks.append(snr_used == snr_val)

            ## [ Enroll：Text <————> Query：Audi ]
            post_t_a = self.fc_t_a(embd_t_a)
            if _use_balance:
                loss_t_a = per_condition_loss(self.BCE_Loss_none(post_t_a, label).squeeze(-1), snr_masks)
            else:
                loss_t_a = self.BCE_Loss(post_t_a, label)

            ## [ Enroll：Audi <————> Query：Audi ]
            post_a_a = self.fc_a_a(embd_a_a)
            if _use_balance:
                loss_a_a = per_condition_loss(self.BCE_Loss_none(post_a_a, label).squeeze(-1), snr_masks)
            else:
                loss_a_a = self.BCE_Loss(post_a_a, label)

            ## [ Enroll：Text+Audi <————> Query：Audi ]
            embd_ta_a = torch.cat((embd_t_a, embd_a_a), dim = 1)
            post_ta_a = self.fc_ta_a(embd_ta_a)
            if _use_balance:
                loss_ta_a = per_condition_loss(self.BCE_Loss_none(post_ta_a, label).squeeze(-1), snr_masks)
            else:
                loss_ta_a = self.BCE_Loss(post_ta_a, label)

            ## [ Enroll：Text+Audi <————> Query：Audi+Vide ]
            embd_ta_va = torch.cat((embd_t_v, embd_t_a, embd_a_v, embd_a_a), dim = 1)
            post_ta_va = self.fc_ta_va(embd_ta_va)
            if _use_balance:
                loss_ta_va = per_condition_loss(self.BCE_Loss_none(post_ta_va, label).squeeze(-1), snr_masks)
            else:
                loss_ta_va = self.BCE_Loss(post_ta_va, label)

            ## [ Enroll：Text+Vide+Audi <————> Query：Audi ]
            embd_tva_a = torch.cat((embd_t_a, embd_v_a, embd_a_a), dim = 1)
            post_tva_a = self.fc_tva_a(embd_tva_a)
            if _use_balance:
                loss_tva_a = per_condition_loss(self.BCE_Loss_none(post_tva_a, label).squeeze(-1), snr_masks)
            else:
                loss_tva_a = self.BCE_Loss(post_tva_a, label)

            ## [ Enroll：Text+Vide+Audi <————> Query：Audi+Vide ]
            embd_tva_va = torch.cat((embd_t_v, embd_t_a, embd_v_v, embd_v_a, embd_a_v, embd_a_a), dim = 1)
            post_tva_va = self.fc_tva_va(embd_tva_va)
            if _use_balance:
                loss_tva_va = per_condition_loss(self.BCE_Loss_none(post_tva_va, label).squeeze(-1), snr_masks)
            else:
                loss_tva_va = self.BCE_Loss(post_tva_va, label)

            out = post_tva_va

            # ============================================================
            # Decision-Level Invariance: teacher forward with clean audio
            # ============================================================
            if self.lambda_inv > 0 and 'clean_com_audi_fea' in data and not getattr(self, '_in_teacher_pass', False):
                z_noisy = post_tva_va  # [B, 1] student logit (already computed)

                with torch.no_grad():
                    was_training = self.training
                    self.eval()
                    self._in_teacher_pass = True
                    try:
                        data_clean = dict(data)
                        data_clean['com_audi_fea'] = data['clean_com_audi_fea']
                        teacher_out = self.forward(
                            data_clean, meta, fa_path,
                            modality='tva_va',
                            video_ablation_mode=video_ablation_mode,
                        )
                        z_clean = teacher_out[0]  # first element is the logit
                    finally:
                        self._in_teacher_pass = False
                        self.train(was_training)

                # KL(sigma(z_clean/tau) || sigma(z_noisy/tau))
                tau = self.inv_temperature
                p_clean = torch.sigmoid(z_clean / tau)  # teacher (no grad)
                p_noisy = torch.sigmoid(z_noisy / tau)  # student (has grad)

                # Per-sample KL: p*log(p/q) + (1-p)*log((1-p)/(1-q))
                eps = 1e-7
                p = p_clean.clamp(eps, 1 - eps)
                q = p_noisy.clamp(eps, 1 - eps)
                per_sample_kl = p * (p.log() - q.log()) + (1 - p) * ((1 - p).log() - (1 - q).log())
                per_sample_kl = per_sample_kl.view(-1)  # [B]

                # Teacher correctness mask (§1.1)
                if self.inv_teacher_mask == 'on':
                    teacher_pred = (torch.sigmoid(z_clean) > 0.5).float().view(-1)  # [B]
                    true_label = meta['label'].float().view(-1)  # [B]
                    mask = (teacher_pred == true_label).float()  # 1=correct, 0=wrong
                    inv_teacher_mask_ratio = mask.mean()
                    inv_loss = (per_sample_kl * mask).sum() / mask.sum().clamp(min=1.0)
                else:
                    inv_loss = per_sample_kl.mean()
                    inv_teacher_mask_ratio = torch.tensor(1.0, device=out.device)

                inv_loss = inv_loss.to(out.device)
        else:
            if modality == 't_a':                                       ## [ Enroll：Text           <————> Query：Audi ]
                out = self.fc_t_a(embd_t_a)
            elif modality == 'a_a':                                     ## [ Enroll：Audi           <————> Query：Audi ]
                out = self.fc_a_a(embd_a_a)
            elif modality == 'ta_a':                                    ## [ Enroll：Text+Audi      <————> Query：Audi ]
                embd_ta_a = torch.cat((embd_t_a, embd_a_a), dim = 1) 
                out = self.fc_ta_a(embd_ta_a)
            elif modality == 'ta_va':                                   ## [ Enroll：Text+Audi      <————> Query：Vide+Audi ]
                embd_ta_va = torch.cat((embd_t_v, embd_t_a, embd_a_v, embd_a_a), dim = 1)
                out = self.fc_ta_va(embd_ta_va)
            elif modality == 'tva_a':                                   ## [ Enroll：Text+Vide+Audi <————> Query：Audi ]
                embd_tva_a = torch.cat((embd_t_a, embd_v_a, embd_a_a), dim = 1)
                out = self.fc_tva_a(embd_tva_a)
            elif modality == 'tva_va':                                  ## [ Enroll：Text+Vide+Audi <————> Query：Vide+Audi ]
                embd_tva_va = torch.cat((embd_t_v, embd_t_a, embd_v_v, embd_v_a, embd_a_v, embd_a_a), dim = 1)
                out = self.fc_tva_va(embd_tva_va)

        inv_loss = inv_loss.to(out.device)
        inv_teacher_mask_ratio = inv_teacher_mask_ratio.to(out.device)

        visual_mt_loss = visual_mt_loss.to(out.device)
        if intraword_loss.device != out.device:
            intraword_loss = intraword_loss.to(out.device)
        router_loss = router_loss.to(out.device)
        if return_intermediates:
            intermediates['embd_t_v'] = embd_t_v
            intermediates['embd_t_a'] = embd_t_a
            intermediates['embd_v_v'] = embd_v_v
            intermediates['embd_v_a'] = embd_v_a
            intermediates['embd_a_v'] = embd_a_v
            intermediates['embd_a_a'] = embd_a_a
            return out, claploss_tv, claploss_ta, claploss_vv, claploss_va, claploss_av, claploss_aa, loss_t_a, loss_a_a, loss_ta_a, loss_ta_va, loss_tva_a, loss_tva_va, glm_loss, denoised_loss, visual_mt_loss, intraword_loss, router_loss, per_sample_denoise_loss, r_hat, local_gate, inv_loss, inv_teacher_mask_ratio, per_sample_kl, glm_skip_ratio, glm_entropy, glm_xmodal_ratio, intermediates
        return out, claploss_tv, claploss_ta, claploss_vv, claploss_va, claploss_av, claploss_aa, loss_t_a, loss_a_a, loss_ta_a, loss_ta_va, loss_tva_a, loss_tva_va, glm_loss, denoised_loss, visual_mt_loss, intraword_loss, router_loss, per_sample_denoise_loss, r_hat, local_gate, inv_loss, inv_teacher_mask_ratio, per_sample_kl, glm_skip_ratio, glm_entropy, glm_xmodal_ratio