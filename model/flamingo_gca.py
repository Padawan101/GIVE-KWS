"""
FlamingoGCA: Gated Cross-Attention module for audio-visual fusion.

Based on:
  1. Whisper-Flamingo (Rouditchenko et al., Interspeech 2024)
  2. Router-Gated Cross-Modal Feature Fusion (Lim et al., 2025)

Replaces the legacy VGM (Visual-Guided Masking) denoise module with a
gated cross-attention mechanism that *injects* visual information into
audio features instead of merely masking them.

Two fusion modes:
  - 'additive': x' = x + w * A          (Whisper-Flamingo original)
  - 'convex':   x' = (1 - w) * x + w * A  (default; enables noise cancellation)

where w = tanh(alpha_attn) * local_gate.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class _GCALayer(nn.Module):
    """Single Gated Cross-Attention + FFW layer.

    Parameters
    ----------
    audio_dim : int
        Dimensionality of audio query features (residual trunk).
    video_dim : int
        Dimensionality of video key/value features.
    num_heads : int
        Number of attention heads.
    ffw_ratio : int
        FFW hidden layer multiplier (hidden = audio_dim * ffw_ratio).
    fusion : str
        'additive' or 'convex'.
    dropout : float
        Dropout rate for FFW.
    """

    def __init__(self, audio_dim, video_dim, num_heads, ffw_ratio, fusion, dropout):
        super().__init__()
        self.fusion = fusion

        # Layer norms
        self.ln_x = nn.LayerNorm(audio_dim)
        self.ln_f = nn.LayerNorm(audio_dim)

        # Cross-attention: Q from audio, K/V from video (possibly different dim)
        self.mha = nn.MultiheadAttention(
            embed_dim=audio_dim,
            num_heads=num_heads,
            kdim=video_dim,
            vdim=video_dim,
            batch_first=True,
        )

        # Feed-forward network
        ffw_hidden = audio_dim * ffw_ratio
        self.ffw = nn.Sequential(
            nn.Linear(audio_dim, ffw_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffw_hidden, audio_dim),
        )

        # Zero-initialized scalar gates — the soul of the design
        self.alpha_attn = nn.Parameter(torch.zeros(1))
        self.alpha_ffw = nn.Parameter(torch.zeros(1))

    def forward(self, x, v_normed, key_padding_mask, x_mask, local_gate, has_video):
        """
        Parameters
        ----------
        x : [B, T_a, D_a]
        v_normed : [B, T_v, D_v]  (already LN'd by the parent module)
        key_padding_mask : [B, T_v]  (True = ignore)
        x_mask : [B, T_a, 1]  (1 = valid)
        local_gate : [B, T_a, 1] or scalar 1.0
        has_video : [B]  (bool; False → bypass)

        Returns
        -------
        y : [B, T_a, D_a]
        """
        # --- Cross-attention branch ---
        x_normed = self.ln_x(x)
        A, _ = self.mha(
            query=x_normed,
            key=v_normed,
            value=v_normed,
            key_padding_mask=key_padding_mask,
        )

        # Gate weight
        if getattr(self, 'override_w_zero', False):
            w = torch.zeros_like(torch.tanh(self.alpha_attn)) * local_gate
        else:
            w = torch.tanh(self.alpha_attn) * local_gate  # [B,T_a,1] or broadcast

        # Fusion
        if self.fusion == 'additive':
            x_prime = x + w * A
        else:  # convex
            x_prime = (1.0 - w) * x + w * A

        # --- FFW branch (always additive, per spec §2.2 note 4) ---
        ffw_out = self.ffw(self.ln_f(x_prime))
        y = x_prime + torch.tanh(self.alpha_ffw) * ffw_out

        # Bypass for samples with no valid video frames
        # has_video: [B] → [B, 1, 1]
        hv = has_video.view(-1, 1, 1).float()
        y = hv * y + (1.0 - hv) * x

        # Ensure padding positions stay zero
        y = y * x_mask

        return y


class FlamingoGCA(nn.Module):
    """Multi-layer Gated Cross-Attention for audio-visual fusion.

    Drop-in replacement for the legacy VGM denoise module.

    Parameters
    ----------
    audio_dim : int
        Whisper-Tiny feature dim (384).
    video_dim : int
        256 (cnn_resnet) or 1024 (avhubert).
    num_heads : int
        Number of attention heads (default 6; 384/6 = 64 per head).
    ffw_ratio : int
        FFW hidden multiplier (default 4; hidden = 1536).
    num_layers : int
        Number of stacked GCA layers (default 1).
    fusion : str
        'additive' or 'convex' (default 'convex').
    dropout : float
        Dropout in FFW (default 0.0).
    """

    def __init__(
        self,
        audio_dim=384,
        video_dim=1024,
        num_heads=6,
        ffw_ratio=4,
        num_layers=1,
        fusion='convex',
        dropout=0.0,
    ):
        super().__init__()
        assert fusion in ('additive', 'convex'), f"Unknown fusion mode: {fusion}"
        self.fusion = fusion
        self.num_layers = num_layers

        # Shared video LayerNorm (applied once, reused across layers)
        self.ln_v = nn.LayerNorm(video_dim)

        # Stacked GCA layers (each has independent α, weights)
        self.layers = nn.ModuleList([
            _GCALayer(audio_dim, video_dim, num_heads, ffw_ratio, fusion, dropout)
            for _ in range(num_layers)
        ])

    def forward(self, x, v, x_mask, v_mask, local_gate=None):
        """
        Parameters
        ----------
        x : [B, T_a, 384]
            Query audio features (padding already zeroed by com_audi_mask).
        v : [B, T_v, video_dim]
            Video features (raw, pre-projection).
        x_mask : [B, T_a, 1]
            1 = valid audio frame.
        v_mask : [B, T_v, 1]
            1 = valid video frame.
        local_gate : [B, T_a, 1] or None
            Stage 2 per-frame reliability gate. None → g ≡ 1.

        Returns
        -------
        y : [B, T_a, 384]
        """
        if local_gate is None:
            local_gate = 1.0

        # Full-padding defense: detect samples with zero valid video frames
        has_video = v_mask.sum(dim=(1, 2)) > 0  # [B]

        # key_padding_mask for nn.MultiheadAttention: True = ignore
        # v_mask is [B, T_v, 1] with 1=valid → squeeze and invert
        key_padding_mask = (v_mask.squeeze(-1) == 0)  # [B, T_v], True=pad

        # Normalize video features once (shared across layers)
        v_normed = self.ln_v(v)

        # Prevent NaN in MHA: if a sample has all True in key_padding_mask,
        # PyTorch MHA softmax will return NaN. We unmask the first token for
        # these samples (their output will be discarded by has_video bypass anyway).
        all_padded = key_padding_mask.all(dim=-1)  # [B]
        if all_padded.any():
            key_padding_mask[all_padded, 0] = False

        y = x
        for layer in self.layers:
            y = layer(y, v_normed, key_padding_mask, x_mask, local_gate, has_video)

        return y

    def get_gate_values(self):
        """Return dict of tanh(α) values for monitoring/logging."""
        values = {}
        for i, layer in enumerate(self.layers):
            prefix = f"layer{i}_" if self.num_layers > 1 else ""
            values[f'{prefix}tanh_alpha_attn'] = torch.tanh(layer.alpha_attn).item()
            values[f'{prefix}tanh_alpha_ffw'] = torch.tanh(layer.alpha_ffw).item()
        return values


class FrameReliabilityPredictor(nn.Module):
    """Stage 2: Predict per-frame audio reliability from noisy features.

    Outputs r̂ ∈ (0, 1).
    Local gate g = 1 − a·r̂, where a = sigmoid(a_raw).
    Supervised by r_target = exp(−d_t / τ) where d_t is relative L2 distance.

    Architecture: Linear(384→128) → GELU → Linear(128→1) → Sigmoid
    """

    def __init__(self, audio_dim=384, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(audio_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )
        # Learnable gate scalar: a_raw. 
        # a = sigmoid(a_raw) ∈ (0, 1)
        # Initialize a_raw = -2.0 → a ≈ 0.12 (near identity but healthy gradient)
        self.gate_a_raw = nn.Parameter(torch.tensor(-2.0))

    def forward(self, x):
        """
        Parameters
        ----------
        x : [B, T_a, 384]
            Noisy audio features.

        Returns
        -------
        r_hat : [B, T_a, 1]
            Predicted reliability (high = clean, low = noisy).
        """
        return self.net(x)

    def compute_gate(self, r_hat):
        """Learnable gate mapping without hard boundaries.

        a = sigmoid(a_raw)
        g = 1 − a · r̂

        With a_raw → -inf (a ≈ 0): g ≈ 1 → no gating (E1a behavior).
        With a_raw → +inf (a ≈ 1): g ≈ 1 − r̂ → original E4 behavior.

        Parameters
        ----------
        r_hat : [B, T_a, 1]

        Returns
        -------
        gate : [B, T_a, 1]
        """
        a = torch.sigmoid(self.gate_a_raw)
        return 1.0 - a * r_hat

    @staticmethod
    def compute_target(noisy_fea, clean_fea, mask, tau=1.0):
        """Compute supervised reliability target using relative L2 distance.

        d_t = ||noisy_t − clean_t||² / (||clean_t||² + ε)
        r_t = exp(−d_t / τ)

        Parameters
        ----------
        noisy_fea : [B, T_a, D]
        clean_fea : [B, T_a, D]
        mask : [B, T_a, 1]  (1 = valid)
        tau : float
            Temperature controlling dynamic range. Calibrated so that
            −10dB median ∈ [0.4, 0.6], clean ≈ 1.0, 9dB ≥ 0.85.

        Returns
        -------
        r_target : [B, T_a, 1]  (detached)
        """
        with torch.no_grad():
            diff = noisy_fea - clean_fea  # [B, T_a, D]
            # Per-frame relative squared error
            d_t = (diff * diff).sum(dim=-1) / ((clean_fea * clean_fea).sum(dim=-1) + 1e-8)
            # Map to (0, 1] via exponential
            r_target = torch.exp(-d_t / tau).unsqueeze(-1)  # [B, T_a, 1]
            # Zero out padding positions
            r_target = r_target * mask
        return r_target

    @staticmethod
    def compute_loss(r_hat, r_target, mask):
        """MSE loss over valid frames only.

        Parameters
        ----------
        r_hat : [B, T_a, 1]
        r_target : [B, T_a, 1]
        mask : [B, T_a, 1]

        Returns
        -------
        loss : scalar tensor
        """
        # Only compute loss on valid frames
        valid = mask.squeeze(-1).bool()  # [B, T_a]
        if valid.sum() == 0:
            return torch.tensor(0.0, device=r_hat.device, requires_grad=True)
        diff = (r_hat.squeeze(-1) - r_target.squeeze(-1)) ** 2  # [B, T_a]
        loss = diff[valid].mean()
        return loss
