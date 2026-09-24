#!/usr/bin/env python3
"""Phase 2: Convert raw-LMDB to feature-LMDB.

Run from MISP-QEKS/:
    python3 scripts/phase2_raw_to_feature_lmdb.py

Reads raw bytes from Phase 1 LMDB, runs GPU feature extraction
(Whisper + CNN-ResNet) and CPU preprocessing (G2P, noise mixing),
then writes feature dicts to feature-LMDB using msgpack + msgpack_numpy.

Architecture (same as build_misp_features.py, only IO layer changed):
  - PairPrefetchDataset reads from raw-LMDB (lazy init, buffers=True)
  - DataLoader num_workers handle CPU work: wav decode, mp4 decode,
    G2P, noise mixing, mel spectrogram
  - Main thread does GPU inference (batched Whisper + VideoEncoder)
  - Main thread writes to feature-LMDB (single-thread, commit every N)
"""
import io
import os
import sys
import wave
import math
import random
import numpy as np
from tqdm import tqdm

import torch
import torch.nn.functional as F
import torch.multiprocessing
from torch.utils.data import Dataset, DataLoader

import av
import lmdb
import msgpack
import msgpack_numpy

torch.multiprocessing.set_sharing_strategy("file_system")
# Patch msgpack for numpy support
msgpack_numpy.patch()

# Add data_prepare to path for Whisper / G2P / Lipreading imports
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
DATA_PREPARE_DIR = os.path.join(REPO_ROOT, "data_prepare")
sys.path.append(DATA_PREPARE_DIR)

import whisper
from g2p.g2p_en.g2p import G2p
from lipreading.video_encoder import GrayCropFlip, CNN_Resnet

# ============================================================
# Configuration
# ============================================================
OUTPUT_DIR = os.path.join(REPO_ROOT, "local_data")
NOISE_DIR = os.path.join(REPO_ROOT, "..", "dataset", "noise")

# ── Lip ROI alignment flag ──────────────────────────────────
# When True:  read pre-aligned 96×96 lip ROI from lip_roi LMDB
#             (produced by phase1_5_lip_roi_lmdb.py)
# When False: original behaviour (decode mp4, resize whole frame)
USE_LIP_ROI = True
# Output directory: separate from baseline so both coexist
FEATURE_OUTPUT_DIR = os.path.join(
    OUTPUT_DIR, "lmdb_lip_roi" if USE_LIP_ROI else "lmdb"
)
# ────────────────────────────────────────────────────────────

SNR_LIST_TRAIN = [3, 6, 9, 0, -5, -10]
SNR_LIST_TEST = [5, 0, -5, -10]

NOISE_CORPUS_DIRS = [
    "GenHome", "GenMusic", "TV", "Store",
    "WindAirCon", "WindFan", "babble_noise",
]
NOISE_WEIGHTS = [0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.70]

SUBSETS = ["dev_seen", "dev_unseen"]
MAX_PAIRS = None  # Set to small int for debug

# Per-subset SNR configuration
SUBSET_SNR_CONFIG = {
    "train":       SNR_LIST_TRAIN,
    "dev_seen":    SNR_LIST_TEST,
    "dev_unseen":  SNR_LIST_TEST,
    "eval_seen":   SNR_LIST_TEST,
    "eval_unseen": SNR_LIST_TEST,
    # Unlabeled subsets: already noisy environment, don't mix noise
    "eval_seen_unlabeled":   [],
    "eval_unseen_unlabeled": [],
}

PAIR_CHUNK_SIZE = 32  # GPU batch size (pairs per batch)
NUM_WORKERS = 8  # CPU DataLoader workers
FEATURE_COMMIT_EVERY = 1000
FEATURE_MAP_SIZE = 700 * 1024 ** 3  # 700 GB (train ~440GB actual)

seed = 42
random.seed(seed)
np.random.seed(seed)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================================
# Load pretrained encoders (same as build_misp_features.py)
# ============================================================
print("=> Loading Whisper Tiny...")
whisper_enc = whisper.load_model(
    os.path.join(DATA_PREPARE_DIR, "whisper/ckps/tiny.pt")
).to(device)

print("=> Loading Lipreading ResNet...")
cnn_resnet = CNN_Resnet(output_dim=256)
gray_crop_flip = GrayCropFlip(channel_input="rgb")
gray_crop_flip.to(device)
lipreading_ckpt = os.path.join(REPO_ROOT, "model/lipreading/lipreading_LRW_0.8018.pt")
checkpoint = torch.load(lipreading_ckpt, map_location=device, weights_only=True)
cnn_resnet.load_state_dict(checkpoint)
cnn_resnet.to(device)
cnn_resnet.eval()
print(f"=> Using device: {device}")


# ============================================================
# Utility functions
# ============================================================
def read_audio_from_bytes(wav_bytes):
    """Decode wav bytes → (sample_width, frame_rate, numpy array)."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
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
    return sample_width, frame_rate, np.frombuffer(audio_data, dtype=dtype)


def get_wav_nframes(wav_bytes):
    """Get frame count from wav bytes (for audio mask computation)."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        return wf.getnframes()


def read_lip_video_from_bytes(mp4_bytes, target_size=(96, 96)):
    """Decode mp4 bytes → numpy [T, H, W, 3] uint8."""
    container = av.open(io.BytesIO(mp4_bytes), format="mp4")
    frames = []
    for frame in container.decode(video=0):
        frames.append(frame.to_ndarray(format="rgb24"))
    container.close()
    vframes = np.stack(frames)
    T, H, W, C = vframes.shape
    if H != target_size[0] or W != target_size[1]:
        t = torch.from_numpy(vframes).permute(0, 3, 1, 2).float()
        t = F.interpolate(t, size=target_size, mode="bilinear", align_corners=False)
        vframes = t.permute(0, 2, 3, 1).byte().numpy()
    return vframes


def parse_label_str(content):
    """Parse label text. Supports synthetic unlabeled format with empty query.

    Labeled format (space-separated):  'enrollment:WORD query:WORD label:0'
    Synthetic format (tab-separated):  'enrollment:WORD\tquery:\tlabel:0'
    """
    # Use tab separator if present (synthetic), fallback to whitespace
    if "\t" in content:
        parts = content.strip().split("\t")
    else:
        parts = content.strip().split()
    anc_text = com_text = ""
    label = 0
    for p in parts:
        if p.startswith("enrollment:"):
            anc_text = p.split(":", 1)[1]
        elif p.startswith("query:"):
            com_text = p.split(":", 1)[1]
        elif p.startswith("label:"):
            label_str = p.split(":", 1)[1]
            label = int(label_str) if label_str else 0
    return anc_text, com_text, label


def list_edit_distance(list1, list2):
    """Edit distance between two lists."""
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
    """Classify: positive / hard_negative / easy_negative."""
    if label == 1:
        return "positive"
    distance = list_edit_distance(anc_phn_list, com_phn_list)
    max_len = max(len(anc_phn_list), len(com_phn_list))
    if distance in [1, 2, 3] and max_len > 0 and distance < max_len / 2:
        return "hard_negative"
    return "easy_negative"


def audioAddNoiseScale(clean_wav, noise_wav, snr):
    """Mix noise into clean audio at given SNR."""
    clean_wav = np.array(clean_wav, dtype=np.float32)
    noise_wav = np.array(noise_wav, dtype=np.float32)
    clean_power = np.mean(clean_wav ** 2)
    if len(noise_wav) > len(clean_wav):
        start = random.randint(0, len(noise_wav) - len(clean_wav))
        noise_wav = noise_wav[start: start + len(clean_wav)]
    else:
        noise_wav = np.pad(noise_wav, (0, len(clean_wav) - len(noise_wav)), "wrap")
    noise_power = np.mean(noise_wav ** 2)
    if noise_power == 0:
        return clean_wav
    scaling = np.sqrt(clean_power / (10 ** (snr / 10) * noise_power))
    return clean_wav + noise_wav * scaling


# Global noise file cache (populated once at startup, shared across workers via fork)
_NOISE_FILE_CACHE = {}


def _build_noise_cache():
    """Pre-scan noise directories once. Call before spawning workers."""
    global _NOISE_FILE_CACHE
    for corpus in NOISE_CORPUS_DIRS:
        corpus_path = os.path.join(NOISE_DIR, corpus)
        if os.path.isdir(corpus_path):
            _NOISE_FILE_CACHE[corpus] = os.listdir(corpus_path)
        else:
            _NOISE_FILE_CACHE[corpus] = []
    total = sum(len(v) for v in _NOISE_FILE_CACHE.values())
    print(f"=> Noise cache: {total} files across {len(_NOISE_FILE_CACHE)} corpora")


def load_random_noise():
    """Load a random noise wav from the cached noise corpus."""
    corpus = random.choices(NOISE_CORPUS_DIRS, weights=NOISE_WEIGHTS, k=1)[0]
    files = _NOISE_FILE_CACHE.get(corpus, [])
    if not files:
        raise RuntimeError(f"No noise files in corpus {corpus}")
    noise_path = os.path.join(NOISE_DIR, corpus, random.choice(files))
    _, _, noise_wav = read_audio_from_bytes(open(noise_path, "rb").read())
    return noise_wav


# ============================================================
# GPU encoder functions (unchanged from build_misp_features.py)
# ============================================================
def AudioEncoderBatch(mel_list):
    """Batch Whisper encode: list of mel [80,3000] numpy → list of [1,100,384] numpy."""
    mel_batch = torch.stack([torch.from_numpy(m) for m in mel_list]).to(device)
    with torch.no_grad():
        embeds = whisper_enc.encoder(mel_batch)
    embeds = embeds.cpu().detach()[:, :100, :]
    return [embeds[i : i + 1].numpy() for i in range(len(mel_list))]


def VideoEncoder(lip_np):
    """Encode single lip video [T,H,W,3] → numpy [1,T,256]."""
    lip = torch.from_numpy(lip_np).to(torch.float32)
    gray_lip, _ = gray_crop_flip(lip)
    batched = gray_lip.unsqueeze(0).to(device)
    with torch.no_grad():
        embed = cnn_resnet(batched)
    return embed.cpu().detach().numpy()


def VideoEncoderBatch(lip_list):
    """Process list of lip videos sequentially (3D conv requires per-video)."""
    return [VideoEncoder(lip) for lip in lip_list]


# ============================================================
# Dataset: reads from raw-LMDB, does CPU preprocessing
# ============================================================
class PairPrefetchDataset(Dataset):
    """CPU workers: read raw bytes from LMDB, decode, G2P, noise mix, mel."""

    def __init__(self, raw_lmdb_path, pair_ids, snr_list,
                 lip_roi_lmdb_path=None):
        self.raw_lmdb_path = raw_lmdb_path
        self.lip_roi_lmdb_path = lip_roi_lmdb_path
        self.pair_ids = pair_ids
        self.snr_list = snr_list
        self._g2p = G2p()
        # LMDB lazy init (方針 C: 不在 __init__ 開 env)
        self._env = None
        self._txn = None
        self._roi_env = None
        self._roi_txn = None

    def _ensure_env(self):
        if self._env is None:
            self._env = lmdb.open(
                self.raw_lmdb_path,
                readonly=True,
                lock=False,
                readahead=False,
                meminit=False,
                subdir=True,
            )
            self._txn = self._env.begin(write=False, buffers=True)
        if self.lip_roi_lmdb_path and self._roi_env is None:
            self._roi_env = lmdb.open(
                self.lip_roi_lmdb_path,
                readonly=True,
                lock=False,
                readahead=False,
                meminit=False,
                subdir=True,
            )
            self._roi_txn = self._roi_env.begin(write=False, buffers=True)

    def __len__(self):
        return len(self.pair_ids)

    def _read(self, pair_id, suffix):
        """Read required key, raise KeyError if missing."""
        key = f"{pair_id}:{suffix}".encode("ascii")
        val = self._txn.get(key)
        if val is None:
            raise KeyError(f"Missing required key: {key}")
        return bytes(val)

    def _try_read(self, pair_id, suffix):
        """Read optional key, return None if missing."""
        key = f"{pair_id}:{suffix}".encode("ascii")
        val = self._txn.get(key)
        return bytes(val) if val is not None else None

    def __getitem__(self, idx):
        self._ensure_env()
        pair_id = self.pair_ids[idx]

        try:
            # Required keys
            mp4_anc = self._read(pair_id, "mp4_anc")
            mp4_com = self._read(pair_id, "mp4_com")
            label_bytes = self._read(pair_id, "label")
            # Optional keys (unlabeled subsets may not have these)
            wav_anc = self._try_read(pair_id, "wav_anc")
            wav_com = self._try_read(pair_id, "wav_com")
            tg_anc = self._try_read(pair_id, "tg_anc")
            tg_com = self._try_read(pair_id, "tg_com")
        except KeyError:
            return None

        # Parse label (synthetic for unlabeled: 'enrollment:WORD\tquery:\tlabel:0')
        anc_text, com_text, label = parse_label_str(label_bytes.decode("utf-8"))

        # G2P (com_text may be empty for unlabeled subsets)
        anc_phn_list = self._g2p(anc_text)
        anc_text_emb = self._g2p.embedding(anc_text)  # numpy
        if com_text:
            com_phn_list = self._g2p(com_text)
            com_text_emb = self._g2p.embedding(com_text)  # numpy
        else:
            com_phn_list = []
            com_text_emb = np.zeros((0, 256), dtype=np.float32)

        # Classify pair type (unlabeled: can't classify, use placeholder)
        if com_text:
            datatype = classify_pair_type(label, anc_phn_list, com_phn_list)
        else:
            datatype = "easy_negative"  # placeholder, won't be used in inference

        # Decode audio
        if wav_anc is not None:
            _, _, anc_wav = read_audio_from_bytes(wav_anc)
            anc_n_frames = get_wav_nframes(wav_anc)
        else:
            raise RuntimeError(f"{pair_id}: wav_anc missing and mp4 audio extraction not implemented")

        if wav_com is not None:
            _, _, com_wav = read_audio_from_bytes(wav_com)
            com_n_frames = get_wav_nframes(wav_com)
        else:
            raise RuntimeError(f"{pair_id}: wav_com missing")

        # Decode lip video (or read pre-aligned ROI from lip_roi LMDB)
        if self._roi_txn is not None:
            # Read pre-aligned lip ROI from Phase 1.5 LMDB
            roi_anc_key = f"{pair_id}:lip_anc".encode("ascii")
            roi_com_key = f"{pair_id}:lip_com".encode("ascii")
            roi_anc_val = self._roi_txn.get(roi_anc_key)
            roi_com_val = self._roi_txn.get(roi_com_key)
            if roi_anc_val is not None and roi_com_val is not None:
                anc_lip = msgpack.unpackb(bytes(roi_anc_val), raw=False)
                com_lip = msgpack.unpackb(bytes(roi_com_val), raw=False)
                # Ensure numpy array
                anc_lip = np.asarray(anc_lip, dtype=np.uint8)
                com_lip = np.asarray(com_lip, dtype=np.uint8)
            else:
                # Fallback to raw mp4 decode if lip ROI missing for this pair
                anc_lip = read_lip_video_from_bytes(mp4_anc)
                com_lip = read_lip_video_from_bytes(mp4_com)
        else:
            anc_lip = read_lip_video_from_bytes(mp4_anc)
            com_lip = read_lip_video_from_bytes(mp4_com)

        # TextGrid strings (empty if not present)
        anc_tg_str = tg_anc.decode("utf-8") if tg_anc is not None else ""
        com_tg_str = tg_com.decode("utf-8") if tg_com is not None else ""

        # Noise mixing (skip if snr_list is empty for unlabeled subsets)
        noisy_com_mels = []
        for snr in self.snr_list:
            noise_wav = load_random_noise()
            noisy_com = audioAddNoiseScale(com_wav, noise_wav, snr)
            mel = whisper.log_mel_spectrogram(
                whisper.pad_or_trim(noisy_com.astype(np.float32) / 32768.0)
            ).numpy()
            noisy_com_mels.append(mel)

        anc_mel = whisper.log_mel_spectrogram(
            whisper.pad_or_trim(anc_wav.astype(np.float32) / 32768.0)
        ).numpy()
        com_mel = whisper.log_mel_spectrogram(
            whisper.pad_or_trim(com_wav.astype(np.float32) / 32768.0)
        ).numpy()

        return {
            "pair_id": pair_id,
            "anc_mel": anc_mel,
            "com_mel": com_mel,
            "anc_lip": anc_lip,
            "com_lip": com_lip,
            "anc_text": anc_text,
            "com_text": com_text,
            "anc_phn_list": anc_phn_list,
            "com_phn_list": com_phn_list,
            "anc_text_fea": anc_text_emb,
            "com_text_fea": com_text_emb,
            "datatype": datatype,
            "label": label,
            "noisy_com_mels": noisy_com_mels,  # may be empty list (unlabeled)
            "anc_textgrid_str": anc_tg_str,
            "com_textgrid_str": com_tg_str,
            "anc_n_frames": anc_n_frames,
            "com_n_frames": com_n_frames,
        }


def collate_skip_none(batch):
    """Filter out None items (missing data)."""
    return [item for item in batch if item is not None]


# ============================================================
# Feature LMDB writer (single-thread, main process)
# ============================================================
_feat_env = None
_feat_txn = None
_feat_write_count = 0
_feat_keys_list = []


def _read_existing_done_keys(lmdb_path):
    """Read done pair_ids from existing feature-LMDB (read-only, no writer open).

    Reads __keys__ (finalized) or __keys_partial__ (mid-run checkpoint)
    to avoid expensive cursor scan over the entire LMDB.

    Returns:
        set of pair_ids already in LMDB (empty if nothing usable found)
    """
    done_keys = set()
    if not os.path.exists(os.path.join(lmdb_path, "data.mdb")):
        return done_keys
    try:
        tmp_env = lmdb.open(lmdb_path, readonly=True, lock=False, subdir=True)
        with tmp_env.begin() as txn:
            keys_bytes = txn.get(b"__keys__") or txn.get(b"__keys_partial__")
            if keys_bytes:
                done_keys = set(msgpack.unpackb(keys_bytes, raw=False))
            # If neither exists, return empty set (start fresh)
        tmp_env.close()
    except Exception as e:
        print(f"  WARNING: cannot read existing LMDB ({e}), starting fresh")
    return done_keys


def _init_feature_lmdb(lmdb_path, map_size, done_keys=None):
    """Open the writer env (single call per subset, idempotent).

    Args:
        done_keys: if provided, carry over as the starting _feat_keys_list
                   so subsequent commits include both resumed and new keys.
    """
    global _feat_env, _feat_txn, _feat_write_count, _feat_keys_list
    os.makedirs(lmdb_path, exist_ok=True)
    _feat_env = lmdb.open(
        lmdb_path, map_size=map_size, subdir=True,
        meminit=False, writemap=False,
    )
    _feat_txn = _feat_env.begin(write=True)
    _feat_write_count = 0
    _feat_keys_list = list(done_keys) if done_keys else []


class _LMDBCommitFailure(Exception):
    """Raised when LMDB commit or new-txn-begin fails.

    This must NOT be swallowed by the per-pair try/except — once the writer
    txn is invalidated, every subsequent put() will fail in the same way,
    so we abort cleanly instead of producing tens of thousands of useless
    error messages.
    """
    pass


def _save_pair_to_lmdb(pair_id, feature_dict):
    """Write one pair's features to LMDB. Single-threaded.

    Raises:
        _LMDBCommitFailure: if commit or starting a new write txn fails.
            This is a fatal error — the writer txn is gone and every
            subsequent put() will fail the same way.
    """
    global _feat_txn, _feat_write_count, _feat_keys_list
    key = pair_id.encode("ascii")
    value = msgpack.packb(feature_dict, use_bin_type=True)
    _feat_txn.put(key, value)
    _feat_keys_list.append(pair_id)
    _feat_write_count += 1
    if _feat_write_count % FEATURE_COMMIT_EVERY == 0:
        # Periodic commit: write partial keys checkpoint, commit, start new txn
        try:
            _feat_txn.put(
                b"__keys_partial__",
                msgpack.packb(_feat_keys_list, use_bin_type=True),
            )
            _feat_txn.commit()
            _feat_txn = _feat_env.begin(write=True)
        except lmdb.Error as e:
            # commit() invalidated _feat_txn; begin() failed to give us a new one.
            # Wrap in _LMDBCommitFailure so the per-pair handler upstream
            # propagates it instead of swallowing.
            raise _LMDBCommitFailure(
                f"LMDB commit/begin failed at pair #{_feat_write_count} "
                f"(pair_id={pair_id}): {e}. "
                f"This is fatal — likely causes: disk full, map_size exhausted, "
                f"or filesystem limits. Check `df -h` and `du -sh` on the LMDB dir."
            ) from e


def _finalize_feature_lmdb(subset, snr_list):
    """Write metadata, close env, and reset globals so the next subset starts fresh."""
    global _feat_env, _feat_txn
    try:
        _feat_txn.put(b"__keys__", msgpack.packb(_feat_keys_list, use_bin_type=True))
        _feat_txn.put(b"__count__", msgpack.packb(len(_feat_keys_list)))
        _feat_txn.put(b"__subset__", subset.encode("utf-8"))
        _feat_txn.put(b"__snr_list__", msgpack.packb(snr_list))
        _feat_txn.commit()
    except lmdb.Error as e:
        print(f"  ⚠️  _finalize_feature_lmdb metadata write failed: {e}")
        print(f"      Wrote {len(_feat_keys_list)} pairs into LMDB but "
              f"final __keys__/__count__ metadata is missing.")
        print(f"      Resume will use __keys_partial__ from the most recent commit.")
    finally:
        try:
            _feat_env.close()
        except Exception:
            pass
        # Reset globals — prevents the next subset from inheriting a stale env
        _feat_env = None
        _feat_txn = None


# ============================================================
# Main processing loop
# ============================================================
def process_subset(subset):
    raw_lmdb_path = os.path.join(OUTPUT_DIR, "lmdb", f"raw_{subset}")
    feat_lmdb_path = os.path.join(FEATURE_OUTPUT_DIR, f"features_old{subset}")

    # Lip ROI LMDB path (only used when USE_LIP_ROI=True)
    lip_roi_lmdb_path = None
    if USE_LIP_ROI:
        lip_roi_lmdb_path = os.path.join(OUTPUT_DIR, "lmdb", f"lip_roi_{subset}")
        if not os.path.exists(lip_roi_lmdb_path):
            print(f"  ⚠ WARNING: lip_roi LMDB not found at {lip_roi_lmdb_path}")
            print(f"    Run phase1_5_lip_roi_lmdb.py first! Falling back to raw mp4.")
            lip_roi_lmdb_path = None
        else:
            print(f"  Using lip ROI from: {lip_roi_lmdb_path}")

    if not os.path.exists(raw_lmdb_path):
        print(f"  SKIP: raw LMDB not found at {raw_lmdb_path}")
        return

    snr_list = SUBSET_SNR_CONFIG.get(subset, SNR_LIST_TEST)
    print(f"  SNR list: {snr_list}")
    print(f"  Feature output: {feat_lmdb_path}")

    # Read pair_ids from raw-LMDB
    raw_env = lmdb.open(raw_lmdb_path, readonly=True, lock=False, subdir=True)
    with raw_env.begin() as txn:
        pair_ids = msgpack.unpackb(txn.get(b"__keys__"), raw=False)
    raw_env.close()
    print(f"  Total pairs in raw LMDB: {len(pair_ids):,}")

    if MAX_PAIRS is not None:
        pair_ids = pair_ids[:MAX_PAIRS]
        print(f"  Limited to {MAX_PAIRS} pairs (debug)")

    # Resume: read existing keys without opening writer
    os.makedirs(feat_lmdb_path, exist_ok=True)
    done_keys = _read_existing_done_keys(feat_lmdb_path)
    if done_keys:
        pair_ids = [pid for pid in pair_ids if pid not in done_keys]
        print(f"  Resume: {len(done_keys):,} done, {len(pair_ids):,} remaining")
    # Open writer env (single call, carries done_keys forward if resuming)
    _init_feature_lmdb(feat_lmdb_path, FEATURE_MAP_SIZE, done_keys=done_keys)

    if not pair_ids:
        print("  All pairs already processed!")
        _finalize_feature_lmdb(subset, snr_list)
        return

    # DataLoader
    dataset = PairPrefetchDataset(raw_lmdb_path, pair_ids, snr_list,
                                  lip_roi_lmdb_path=lip_roi_lmdb_path)
    loader = DataLoader(
        dataset,
        batch_size=PAIR_CHUNK_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=collate_skip_none,
        prefetch_factor=2 if NUM_WORKERS > 0 else None,
        persistent_workers=True if NUM_WORKERS > 0 else False,
    )

    n_batches = math.ceil(len(pair_ids) / PAIR_CHUNK_SIZE)
    n_batch_failures = 0
    n_pair_failures = 0
    for batch in tqdm(loader, total=n_batches, desc=f"Phase2 {subset}", ncols=100):
        if not batch:
            continue

        # === GPU: VideoEncoder + AudioEncoder (with error handling) ===
        try:
            all_lips = []
            for item in batch:
                all_lips.append(item["anc_lip"])
                all_lips.append(item["com_lip"])
            all_lip_features = VideoEncoderBatch(all_lips)
            del all_lips

            all_mels = []
            for item in batch:
                all_mels.append(item["anc_mel"])      # clean anc
                all_mels.append(item["com_mel"])      # clean com
                for mel in item["noisy_com_mels"]:     # noisy com × snr_list
                    all_mels.append(mel)
            all_audio_features = AudioEncoderBatch(all_mels)
            del all_mels
        except Exception as e:
            n_batch_failures += 1
            pair_ids_in_batch = [item["pair_id"] for item in batch]
            print(f"  ⚠️  Batch GPU encoding failed ({len(batch)} pairs): {e}")
            print(f"      Pairs: {pair_ids_in_batch[:5]}...")
            continue

        # === Save to feature-LMDB (per-pair error handling) ===
        expected_lips_per_pair = 2  # anc + com
        expected_audios_per_pair = 2 + len(snr_list)  # clean anc/com + noisy × len(snr_list)
        lip_idx = 0
        aud_idx = 0
        for item in batch:
            pair_id = item["pair_id"]
            lip_idx_start = lip_idx
            aud_idx_start = aud_idx
            try:
                anc_vide_fea = all_lip_features[lip_idx]; lip_idx += 1
                com_vide_fea = all_lip_features[lip_idx]; lip_idx += 1

                anc_audi_fea = all_audio_features[aud_idx]; aud_idx += 1
                com_audi_fea = all_audio_features[aud_idx]; aud_idx += 1

                noisy_com_audi_feas = {}
                for snr in snr_list:
                    noisy_fea = all_audio_features[aud_idx]; aud_idx += 1
                    noisy_com_audi_feas[snr] = noisy_fea.squeeze(0)

                anc_vide_squeezed = anc_vide_fea.squeeze(0)
                com_vide_squeezed = com_vide_fea.squeeze(0)

                feature_dict = {
                    "pair_id": pair_id,
                    "anc_text": item["anc_text"],
                    "com_text": item["com_text"],
                    "label": item["label"],
                    "type": item["datatype"],
                    "anc_phn_list": item["anc_phn_list"],
                    "com_phn_list": item["com_phn_list"],
                    "anc_text_fea": item["anc_text_fea"],
                    "com_text_fea": item["com_text_fea"],
                    "anc_audi_fea": anc_audi_fea.squeeze(0),
                    "com_audi_fea": com_audi_fea.squeeze(0),
                    "noisy_com_audi_feas": noisy_com_audi_feas,
                    "anc_vide_fea": anc_vide_squeezed,
                    "com_vide_fea": com_vide_squeezed,
                    "anc_textgrid_str": item["anc_textgrid_str"],
                    "com_textgrid_str": item["com_textgrid_str"],
                    "anc_audi_len": item["anc_n_frames"],
                    "com_audi_len": item["com_n_frames"],
                    "anc_vide_len": anc_vide_squeezed.shape[0],
                    "com_vide_len": com_vide_squeezed.shape[0],
                }

                _save_pair_to_lmdb(pair_id, feature_dict)
            except _LMDBCommitFailure:
                # Fatal: writer txn is gone, propagate up and abort this subset.
                raise
            except Exception as e:
                n_pair_failures += 1
                print(f"  ⚠️  Pair {pair_id} save failed: {e}")
                # Restore indices to "this pair fully consumed" position
                lip_idx = lip_idx_start + expected_lips_per_pair
                aud_idx = aud_idx_start + expected_audios_per_pair
                continue

        # Free GPU data
        del all_lip_features, all_audio_features

    if n_batch_failures or n_pair_failures:
        print(f"  ⚠️  Failures: {n_batch_failures} batches, {n_pair_failures} pairs")
    del loader
    _finalize_feature_lmdb(subset, snr_list)
    print(f"  Done: {feat_lmdb_path}")


def main():
    print("=" * 60)
    print("Phase 2: Raw LMDB → Feature LMDB")
    print("=" * 60)
    print(f"Output    : {FEATURE_OUTPUT_DIR}")
    print(f"Noise dir : {NOISE_DIR}")
    print(f"Lip ROI   : {'ENABLED' if USE_LIP_ROI else 'DISABLED'}")
    print(f"Device    : {device}")
    print()

    # Pre-scan noise directories (once, before any workers spawn)
    _build_noise_cache()

    for subset in SUBSETS:
        print(f"\n{'─' * 60}")
        print(f"Subset: {subset}")
        print(f"{'─' * 60}")
        process_subset(subset)

    print("\n" + "=" * 60)
    print("Phase 2 complete!")
    if USE_LIP_ROI:
        print(f"Features saved to: {FEATURE_OUTPUT_DIR}")
        print("Test with: python3 test.py --use_lmdb --lmdb_dir ./local_data/lmdb_lip_roi ...")
    else:
        print("Next: run  python3 scripts/verify_phase2.py")
    print("=" * 60)


if __name__ == "__main__":
    main()