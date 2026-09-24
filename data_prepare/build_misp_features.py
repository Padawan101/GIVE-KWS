import os
import glob
import torch
import numpy as np
import random
import wave
import math
from tqdm import tqdm
import sys
from torch.utils.data import Dataset, DataLoader
import av
import torch.nn.functional as F
import torch.multiprocessing
import threading
from concurrent.futures import ThreadPoolExecutor, Future

torch.multiprocessing.set_sharing_strategy('file_system')

# Append data_prepare to path to import local modules
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(SCRIPT_DIR)

import whisper
from g2p.g2p_en.g2p import G2p
from lipreading.video_encoder import GrayCropFlip, CNN_Resnet

# ============================================================
# Configuration
# ============================================================
DATASET_ROOT = "../dataset"
OUTPUT_DIR = "./local_data"
REPO_ROOT = "./"
NOISE_DIR = os.path.join(DATASET_ROOT, "noise")

# SNR list for noisy audio augmentation (must match dataloader expectations)
# train uses [3, 6, 9]; dev/eval uses [5, 0, -5, -10]
# The correct list is selected per-subset in the main loop below.
SNR_LIST_TRAIN = [3, 6, 9]
SNR_LIST_TEST = [5, 0, -5, -10]

# Noise corpus directories (mapped to actual dir names in dataset/noise/)
NOISE_CORPUS_DIRS = [
    'GenHome',
    'GenMusic',
    'TV',
    'Store',
    'WindAirCon',
    'WindFan',
    'babble_noise',
]
NOISE_WEIGHTS = [0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.70]

# Subsets to process — change to ["train", "dev_seen", "dev_unseen", ...] for full run
SUBSETS = ["eval_seen", "eval_unseen", "train"]
# Max pairs per subset — set to None for all pairs
MAX_PAIRS = None

# ---- Lip ROI alignment mode ----
# Set True AFTER running preprocess_lip_roi.py to use aligned lip crops.
# When True, reads from <subset>/lip_roi/*.npy instead of <subset>/mp4/*.mp4.
# Features are saved to separate dirs (suffixed _lip_roi) so the original
# unaligned 256-d baseline is preserved for A/B comparison.
USE_LIP_ROI = True
LIP_ROI_OUTPUT_SUFFIX = "_lip_roi"   # appended to output dirs when USE_LIP_ROI

# Whisper batching: process this many pairs' audio in one GPU batch.
# Each pair produces (2 clean + len(snr_list) noisy com) Whisper calls.
# E.g. train: 2+3=5, eval: 2+4=6 calls per pair.
PAIR_CHUNK_SIZE = 32

# Number of CPU workers for parallel IO / G2P / noise mixing.
# Set to 0 for single-threaded (easier to debug).
NUM_WORKERS = 15

seed = 42
random.seed(seed)
np.random.seed(seed)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================================
# Load pretrained encoders
# ============================================================
print("=> Loading Whisper Tiny...")
whisper_enc = whisper.load_model(os.path.join(SCRIPT_DIR, "whisper/ckps/tiny.pt")).to(device)

print("=> Loading Lipreading ResNet...")
cnn_resnet = CNN_Resnet(output_dim=256)
gray_crop_flip = GrayCropFlip(channel_input='rgb')
gray_crop_flip.to(device)
lipreading_ckpt_path = os.path.join(REPO_ROOT, "model/lipreading/lipreading_LRW_0.8018.pt")
checkpoint_pretrain = torch.load(lipreading_ckpt_path, map_location=device, weights_only=True)
cnn_resnet.load_state_dict(checkpoint_pretrain)
cnn_resnet.to(device)
cnn_resnet.eval()


# ============================================================
# Utility functions
# ============================================================
def read_audio(wav_path):
    """Read a .wav file and return (sample_width, frame_rate, audio_array)."""
    with wave.open(wav_path, 'rb') as wf:
        sample_width = wf.getsampwidth()
        frame_rate = wf.getframerate()
        n_frames = wf.getnframes()
        audio_data = wf.readframes(n_frames)
    if sample_width == 2:
        dtype = np.int16
    elif sample_width == 4:
        dtype = np.int32
    else:
        raise ValueError(f"Unsupported sample_width: {sample_width}")
    audio_array = np.frombuffer(audio_data, dtype=dtype)
    return sample_width, frame_rate, audio_array


def AudioEncoderBatch(mel_list):
    """
    Batch-encode a list of mel spectrogram numpy arrays through Whisper.
    mel_list: list of numpy arrays [80, 3000].
    """
    mel_batch = torch.stack([torch.from_numpy(m) for m in mel_list]).to(device)  # [B, 80, 3000]
    with torch.no_grad():
        embeds = whisper_enc.encoder(mel_batch)  # [B, 1500, 384]
    embeds = embeds.cpu().detach()[:, :100, :]   # [B, 100, 384]
    return [embeds[i:i+1].numpy() for i in range(len(mel_list))]


def VideoEncoder(lip_np):
    """Encode a single lip video numpy array [T, H, W, 3] → numpy [1, T, 256].
    Each video must be processed individually through cnn_resnet because
    CNN_Resnet.forward permutes batch/time dims, and the 3D Conv (kernel_size=5
    in temporal dim) requires the temporal axis to belong to a single video."""
    lip = torch.from_numpy(lip_np).to(torch.float32)
    gray_lip, _ = gray_crop_flip(lip)  # [T, 88, 88]
    batched_gray_lip = gray_lip.unsqueeze(0).to(device)  # [1, T, 88, 88]
    with torch.no_grad():
        lip_embed = cnn_resnet(batched_gray_lip)  # [1, T, 256]
    return lip_embed.cpu().detach().numpy()


def VideoEncoderBatch(lip_list):
    """Encode multiple lip videos. Processes each through cnn_resnet individually
    (required by the 3D Conv temporal kernel), but batches CPU grayscale
    preprocessing upfront to minimize Python loop overhead.

    Each lip is numpy [T, H, W, 3]. Returns list of numpy [1, T, 256].
    """
    results = []
    for lip_np in lip_list:
        results.append(VideoEncoder(lip_np))
    return results


def verify_video_encoder_sanity(dataset):
    """Sanity check: verify VideoEncoder output has valid shape, no NaN/Inf,
    reasonable value range, and deterministic output. Run once before main processing.
    (Historical note: a previous equivalence test comparing batched vs individual
    VideoEncoder was removed because CNN_Resnet's batch/time permute makes cross-video
    batching impossible, so the batch function is just a loop — trivially equivalent.)"""
    print("\n=> Running VideoEncoder sanity check...")
    test_item = None
    for i in range(min(len(dataset), 10)):
        item = dataset[i]
        if item is not None:
            test_item = item
            break
    if test_item is None:
        print("   WARNING: No valid test item found, skipping sanity check.")
        return True

    anc_lip = test_item['anc_lip']  # numpy [T, H, W, 3]
    T_in = anc_lip.shape[0]

    # Run twice to check determinism
    out1 = VideoEncoder(anc_lip)
    out2 = VideoEncoder(anc_lip)

    ok = True
    # Shape check
    if out1.shape != (1, T_in, 256):
        print(f"   ❌ Shape mismatch: expected (1, {T_in}, 256), got {out1.shape}")
        ok = False
    # NaN / Inf check
    if np.isnan(out1).any() or np.isinf(out1).any():
        print(f"   ❌ Output contains NaN or Inf!")
        ok = False
    # Value range check
    abs_max = np.max(np.abs(out1))
    if abs_max > 100:
        print(f"   ⚠️ Output abs max = {abs_max:.2f} (unusually large, check checkpoint)")
    # Determinism check
    if not np.allclose(out1, out2, atol=1e-6):
        print(f"   ❌ Non-deterministic! Max diff between two calls: {np.max(np.abs(out1 - out2))}")
        ok = False

    if ok:
        print(f"   ✅ Sanity check PASSED (shape={out1.shape}, abs_max={abs_max:.4f}, deterministic=True)")
    return ok


# --- ThreadPool IO helpers with error tracking ---
_save_fail_count = 0
_save_fail_lock = threading.Lock()
MAX_TOLERABLE_FAILURES = 5  # abort entire run if more than this many saves fail


def _on_pair_save_done(future, pair_id):
    """Callback for pair-level atomic save. Logs errors without blocking."""
    global _save_fail_count
    exc = future.exception()
    if exc is not None:
        with _save_fail_lock:
            _save_fail_count += 1
            count = _save_fail_count
        tqdm.write(f"❌ SAVE FAILED [{pair_id}]: {exc}")
        if count >= MAX_TOLERABLE_FAILURES:
            tqdm.write(f"❌ {count} failures reached MAX_TOLERABLE_FAILURES={MAX_TOLERABLE_FAILURES}, will abort after executor drains.")


def _save_pair_atomic(save_specs, dict_save_path, data_dict, pair_id):
    """Save all features for a single pair, then save the data dict.
    Runs entirely within one thread — no cross-future waits, no deadlock risk.
    Resume invariant: dict is written last, so its existence guarantees all features exist.

    save_specs: list of (path, array) tuples for feature files.
    """
    for path, array in save_specs:
        np.save(path, array)
    np.save(dict_save_path, data_dict)


def parse_label(txt_path):
    """Parse label file: 'enrollment:WORD\\tquery:WORD\\tlabel:0/1'."""
    with open(txt_path, 'r') as f:
        content = f.read().strip()
    parts = content.split()  # splits on any whitespace (tabs, spaces)
    assert len(parts) == 3, f"Unexpected label format in {txt_path}: got {len(parts)} parts: {parts}"
    anc_text = ""
    com_text = ""
    label = 0
    for p in parts:
        if p.startswith("enrollment:"):
            anc_text = p.split(":", 1)[1]
        elif p.startswith("query:"):
            com_text = p.split(":", 1)[1]
        elif p.startswith("label:"):
            label = int(p.split(":", 1)[1])
    return anc_text, com_text, label


def list_edit_distance(list1, list2):
    """Compute edit distance between two phoneme lists (from 1.dataset_build.py)."""
    len1, len2 = len(list1), len(list2)
    dp = [[0] * (len2 + 1) for _ in range(len1 + 1)]
    for i in range(len1 + 1):
        dp[i][0] = i
    for j in range(len2 + 1):
        dp[0][j] = j
    for i in range(1, len1 + 1):
        for j in range(1, len2 + 1):
            if list1[i - 1] == list2[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1]) + 1
    return dp[len1][len2]


def classify_pair_type(label, anc_phn_list, com_phn_list):
    """
    Classify pair type using phoneme edit distance.
    Matches the logic in 1.dataset_build.py for label_3 compatibility.
    
    Returns:
        datatype (str): "positive", "hard_negative", or "easy_negative"
    """
    if label == 1:
        return "positive"
    # label == 0: determine hard vs easy negative
    distance = list_edit_distance(anc_phn_list, com_phn_list)
    max_len = max(len(anc_phn_list), len(com_phn_list))
    if distance in [1, 2, 3] and max_len > 0 and distance < max_len / 2:
        return "hard_negative"
    else:
        return "easy_negative"


def audioAddNoiseScale(clean_wav, noise_wav, snr):
    """Add noise to clean audio at a specified SNR (from 2.feature_extractor_TVA.py)."""
    clean_wav = np.array(clean_wav, dtype=np.float32)
    noise_wav = np.array(noise_wav, dtype=np.float32)
    clean_power = np.mean(clean_wav ** 2)

    if len(noise_wav) > len(clean_wav):
        start_idx = random.randint(0, len(noise_wav) - len(clean_wav))
        noise_wav = noise_wav[start_idx: start_idx + len(clean_wav)]
    else:
        noise_wav = np.pad(noise_wav, (0, len(clean_wav) - len(noise_wav)), 'wrap')

    noise_power = np.mean(noise_wav ** 2)
    if noise_power == 0:
        return clean_wav

    scaling_factor = np.sqrt(clean_power / (10 ** (snr / 10) * noise_power))
    noise_wav = noise_wav * scaling_factor
    noisy_wav = clean_wav + noise_wav
    return noisy_wav


def load_random_noise():
    """Load a random noise wav from the noise corpus (weighted sampling)."""
    corpus = random.choices(NOISE_CORPUS_DIRS, weights=NOISE_WEIGHTS, k=1)[0]
    corpus_path = os.path.join(NOISE_DIR, corpus)
    noise_files = os.listdir(corpus_path)
    noise_path = os.path.join(corpus_path, random.choice(noise_files))
    _, _, noise_wav = read_audio(noise_path)
    return noise_wav


def read_lip_video(mp4_path, target_size=(96, 96)):
    """Read lip ROI video from .mp4 and return numpy array [T, H, W, 3] uint8.
    Resizes to target_size if the spatial dimensions don't match.
    Returns numpy (not Tensor) to avoid shared-memory fd issues in workers."""
    container = av.open(mp4_path)
    frames = []
    for frame in container.decode(video=0):
        arr = frame.to_ndarray(format='rgb24')  # [H, W, 3] uint8
        frames.append(arr)
    container.close()
    vframes = np.stack(frames)  # [T, H, W, 3] numpy
    T, H, W, C = vframes.shape
    if H != target_size[0] or W != target_size[1]:
        t = torch.from_numpy(vframes).permute(0, 3, 1, 2).float()  # [T, C, H, W]
        t = F.interpolate(t, size=target_size, mode='bilinear', align_corners=False)
        vframes = t.permute(0, 2, 3, 1).byte().numpy()  # [T, H, W, C]
    return vframes


def read_lip_roi(npy_path, fallback_mp4_path=None, target_size=(96, 96)):
    """Read pre-aligned lip ROI from .npy (produced by preprocess_lip_roi.py).
    Falls back to raw mp4 whole-frame resize if the .npy is missing."""
    if os.path.exists(npy_path):
        return np.load(npy_path)   # [T, 96, 96, 3] uint8
    if fallback_mp4_path is not None:
        # Graceful fallback — allows partial preprocessing
        return read_lip_video(fallback_mp4_path, target_size)
    raise FileNotFoundError(f"Lip ROI not found: {npy_path}")


# ============================================================
# PyTorch Dataset: CPU workers handle IO, G2P, noise mixing
# ============================================================
class PairPrefetchDataset(Dataset):
    """
    Each __getitem__ reads one pair's files from disk and runs CPU-only
    preprocessing (label parsing, G2P text encoding, audio reading,
    noise mixing). GPU work (Whisper, ResNet) is done in the main thread.
    """
    def __init__(self, label_files, subset_dir, snr_list):
        self.label_files = label_files
        self.subset_dir = subset_dir
        self.snr_list = snr_list
        # Init G2P in main process so forked workers share read-only memory via COW.
        # G2P is lookup-only (no mutable cache), so COW sharing is safe.
        self._g2p = G2p()

    def _get_g2p(self):
        return self._g2p

    def __len__(self):
        return len(self.label_files)

    def __getitem__(self, idx):
        label_path = self.label_files[idx]
        pair_id = os.path.basename(label_path).split('.')[0]

        anc_wav_path = os.path.join(self.subset_dir, "wav", f"{pair_id}_enroll.wav")
        com_wav_path = os.path.join(self.subset_dir, "wav", f"{pair_id}_query.wav")
        anc_lip_src = os.path.join(self.subset_dir, "mp4", f"{pair_id}_enroll.mp4")
        com_lip_src = os.path.join(self.subset_dir, "mp4", f"{pair_id}_query.mp4")

        # Check required files
        required = [anc_wav_path, com_wav_path, anc_lip_src, com_lip_src]
        if not all(os.path.exists(p) for p in required):
            return None  # will be filtered out in collate

        # --- CPU work: parse label ---
        anc_text, com_text, label = parse_label(label_path)

        # --- CPU work: G2P text encoding ---
        local_g2p = self._get_g2p()
        anc_phn_list = local_g2p(anc_text)
        anc_text_emb = local_g2p.embedding(anc_text)  # numpy, avoid Tensor in worker
        com_phn_list = local_g2p(com_text)
        com_text_emb = local_g2p.embedding(com_text)  # numpy, avoid Tensor in worker

        # --- CPU work: classify pair type ---
        datatype = classify_pair_type(label, anc_phn_list, com_phn_list)

        # --- CPU work: read audio files ---
        _, _, anc_wav = read_audio(anc_wav_path)
        _, _, com_wav = read_audio(com_wav_path)

        # --- CPU work: read lip video (aligned ROI or raw mp4) ---
        if USE_LIP_ROI:
            anc_roi_path = os.path.join(self.subset_dir, "lip_roi", f"{pair_id}_enroll.npy")
            com_roi_path = os.path.join(self.subset_dir, "lip_roi", f"{pair_id}_query.npy")
            anc_lip = read_lip_roi(anc_roi_path, anc_lip_src)
            com_lip = read_lip_roi(com_roi_path, com_lip_src)
        else:
            anc_lip = read_lip_video(anc_lip_src)
            com_lip = read_lip_video(com_lip_src)

        # --- CPU work: generate noisy audio (com only) and calculate Mel spectrograms ---
        # Whisper log_mel_spectrogram computes STFT on CPU by default.
        noisy_com_mels = []
        for snr in self.snr_list:
            noise_wav = load_random_noise()
            noisy_com = audioAddNoiseScale(com_wav, noise_wav, snr)
            noisy_com_mel = whisper.log_mel_spectrogram(whisper.pad_or_trim(noisy_com.astype(np.float32) / 32768.0)).numpy()
            noisy_com_mels.append(noisy_com_mel)

        anc_mel = whisper.log_mel_spectrogram(whisper.pad_or_trim(anc_wav.astype(np.float32) / 32768.0)).numpy()
        com_mel = whisper.log_mel_spectrogram(whisper.pad_or_trim(com_wav.astype(np.float32) / 32768.0)).numpy()

        return {
            'pair_id': pair_id,
            'anc_mel': anc_mel,
            'com_mel': com_mel,
            'anc_wav_path': anc_wav_path,
            'com_wav_path': com_wav_path,
            'anc_lip_src': anc_lip_src,
            'com_lip_src': com_lip_src,
            'anc_lip': anc_lip,
            'com_lip': com_lip,
            'anc_text': anc_text,
            'com_text': com_text,
            'anc_phn_list': anc_phn_list,
            'com_phn_list': com_phn_list,
            'anc_text_fea': anc_text_emb,
            'com_text_fea': com_text_emb,
            'datatype': datatype,
            'label': label,
            'noisy_com_mels': noisy_com_mels,
        }


def collate_skip_none(batch):
    """Filter out None items (missing files) from the batch."""
    return [item for item in batch if item is not None]


# ============================================================
# Main processing loop
# ============================================================
for subset in SUBSETS:
    print(f"\n{'='*60}")
    print(f"Processing subset: {subset}")
    print(f"{'='*60}")
    scp_lines = []
    subset_dir = os.path.join(DATASET_ROOT, subset)
    if not os.path.exists(subset_dir):
        print(f"Skip {subset}, directory not found.")
        continue

    # Select SNR list based on subset (matches original author's approach)
    snr_list = SNR_LIST_TRAIN if subset == "train" else SNR_LIST_TEST
    print(f"Using SNR list: {snr_list}")

    # Output directories — separate dirs when USE_LIP_ROI to preserve baseline
    sfx = LIP_ROI_OUTPUT_SUFFIX if USE_LIP_ROI else ""
    fea_save_dir = os.path.join(OUTPUT_DIR, f"features{sfx}", subset)
    lip_dir = os.path.join(fea_save_dir, "lip")
    wav_dir = os.path.join(fea_save_dir, "wav")
    npy_dict_dir = os.path.join(OUTPUT_DIR, f"npy{sfx}", subset)
    scp_out_dir = os.path.join(OUTPUT_DIR, f"dataset_list{sfx}")

    os.makedirs(lip_dir, exist_ok=True)
    os.makedirs(wav_dir, exist_ok=True)
    os.makedirs(npy_dict_dir, exist_ok=True)
    os.makedirs(scp_out_dir, exist_ok=True)

    # Create noisy wav feature directories for the selected SNR list
    for snr in snr_list:
        os.makedirs(os.path.join(fea_save_dir, f"wav_{snr}db"), exist_ok=True)

    label_files = sorted(glob.glob(os.path.join(subset_dir, "label", "*.txt")))
    if MAX_PAIRS is not None:
        label_files = label_files[:MAX_PAIRS]
        print(f"Limited to {MAX_PAIRS} pairs for debug run")

    # --- Resume: skip already processed pairs ---
    resume_count = 0
    filtered_label_files = []
    for lf in label_files:
        pair_id = os.path.basename(lf).split('.')[0]
        dict_path = os.path.join(npy_dict_dir, f"{pair_id}.npy")
        if os.path.exists(dict_path):
            scp_lines.append(dict_path)
            resume_count += 1
        else:
            filtered_label_files.append(lf)
    if resume_count > 0:
        print(f"Resumed: skipping {resume_count} already processed pairs")
    label_files = filtered_label_files
    print(f"Pairs to process: {len(label_files)}")

    # --- DataLoader: CPU workers prefetch IO / G2P / noise mixing ---
    dataset = PairPrefetchDataset(label_files, subset_dir, snr_list)
    loader = DataLoader(
        dataset,
        batch_size=PAIR_CHUNK_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=collate_skip_none,
        prefetch_factor=2 if NUM_WORKERS > 0 else None,
        persistent_workers=True if NUM_WORKERS > 0 else False,
    )

    # Run sanity check on first subset only
    if subset == SUBSETS[0]:
        if not verify_video_encoder_sanity(dataset):
            print("ABORTING: VideoEncoder sanity check failed!")
            sys.exit(1)

    # Reset save failure counter for this subset
    _save_fail_count = 0

    with ThreadPoolExecutor(max_workers=8) as executor:
        for batch in tqdm(loader, total=math.ceil(len(label_files) / PAIR_CHUNK_SIZE)):
            if not batch:
                continue

            # === GPU work: VideoEncoder (per-video, preserves 3D Conv temporal context) ===
            all_lips = []
            for item in batch:
                all_lips.append(item['anc_lip'])
                all_lips.append(item['com_lip'])
            all_lip_features = VideoEncoderBatch(all_lips)
            del all_lips

            # === GPU work: Batched Whisper encoding ===
            all_mels = []
            for item in batch:
                all_mels.append(item['anc_mel'])       # clean anc
                all_mels.append(item['com_mel'])       # clean com
                for noisy_com_mel in item['noisy_com_mels']:  # len(snr_list) × noisy com
                    all_mels.append(noisy_com_mel)

            all_audio_features = AudioEncoderBatch(all_mels)
            del all_mels

            # === Save results: one atomic task per pair via ThreadPoolExecutor ===
            lip_idx = 0
            aud_idx = 0
            for item in batch:
                pair_id = item['pair_id']

                # Collect all (path, array) pairs for this pair's features
                anc_vide_fea = all_lip_features[lip_idx]; lip_idx += 1
                com_vide_fea = all_lip_features[lip_idx]; lip_idx += 1
                anc_vide_fea_path = os.path.join(lip_dir, f"{pair_id}_enroll.npy")
                com_vide_fea_path = os.path.join(lip_dir, f"{pair_id}_query.npy")

                anc_audi_fea = all_audio_features[aud_idx]; aud_idx += 1
                com_audi_fea = all_audio_features[aud_idx]; aud_idx += 1
                anc_audi_fea_path = os.path.join(wav_dir, f"{pair_id}_enroll.npy")
                com_audi_fea_path = os.path.join(wav_dir, f"{pair_id}_query.npy")

                save_specs = [
                    (anc_vide_fea_path, anc_vide_fea),
                    (com_vide_fea_path, com_vide_fea),
                    (anc_audi_fea_path, anc_audi_fea),
                    (com_audi_fea_path, com_audi_fea),
                ]
                for snr in snr_list:
                    noisy_com_fea = all_audio_features[aud_idx]; aud_idx += 1
                    snr_dir = os.path.join(fea_save_dir, f"wav_{snr}db")
                    save_specs.append((os.path.join(snr_dir, f"{pair_id}_query.npy"), noisy_com_fea))

                # Free lip data from memory
                del item['anc_lip'], item['com_lip']

                # Build data dict
                data_dict = {
                    'anc_phn_list': item['anc_phn_list'],
                    'anc_text': item['anc_text'],
                    'anc_text_fea': torch.from_numpy(item['anc_text_fea']),
                    'anc_vide_fea_path': anc_vide_fea_path,
                    'anc_audi_fea_path': anc_audi_fea_path,
                    'anc_lip_path': item['anc_lip_src'],
                    'anc_wav_path': item['anc_wav_path'],
                    'com_phn_list': item['com_phn_list'],
                    'com_text': item['com_text'],
                    'com_text_fea': torch.from_numpy(item['com_text_fea']),
                    'com_vide_fea_path': com_vide_fea_path,
                    'com_audi_fea_path': com_audi_fea_path,
                    'com_lip_path': item['com_lip_src'],
                    'com_wav_path': item['com_wav_path'],
                    'type': item['datatype'],
                    'label': item['label'],
                }
                dict_save_path = os.path.join(npy_dict_dir, f"{pair_id}.npy")

                # Submit one atomic task: saves all features serially, then dict last.
                # Resume invariant: dict written last → its existence guarantees all features exist.
                # No cross-future waits within the pool → zero deadlock risk.
                future = executor.submit(_save_pair_atomic, save_specs, dict_save_path, data_dict, pair_id)
                future.add_done_callback(lambda f, pid=pair_id: _on_pair_save_done(f, pid))
                scp_lines.append(dict_save_path)

            # Early abort if too many failures accumulated
            if _save_fail_count >= MAX_TOLERABLE_FAILURES:
                tqdm.write(f"❌ Aborting processing: {_save_fail_count} pair saves failed.")
                break

    # Check for any save failures before writing SCP
    if _save_fail_count > 0:
        print(f"\n❌ ABORTING subset '{subset}': {_save_fail_count} save operations failed. Not writing SCP file.")
        del loader
        if _save_fail_count >= MAX_TOLERABLE_FAILURES:
            sys.exit(1)
        continue

    # Cleanup persistent workers memory between subsets
    del loader

    # --- Save SCP file ---
    # Dataloader searches: Path(scp_path).rglob('shuf_' + db + '.scp')
    # Map subset names to the names expected by dataloader config
    SUBSET_TO_SCP = {
        "train": "train",
        "dev_seen": "dev_inset",
        "dev_unseen": "dev_outset",
        "eval_seen": "eval_inset",
        "eval_unseen": "eval_outset",
    }
    scp_name = SUBSET_TO_SCP.get(subset, subset)
    scp_path = os.path.join(scp_out_dir, f"shuf_{scp_name}.scp")

    random.shuffle(scp_lines)
    with open(scp_path, 'w') as f:
        f.write("\n".join(scp_lines) + "\n")
    print(f"Saved {len(scp_lines)} items to {scp_path}")

print("\n=> Done!")
