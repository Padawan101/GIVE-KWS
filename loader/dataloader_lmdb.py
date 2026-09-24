"""LMDB-backed DataLoader for MISP-QEKS training and evaluation.

Drop-in replacement for loader/dataloader.py.
Reads pre-extracted features from feature-LMDB (Phase 2 output).

Usage:
    from loader.dataloader_lmdb import get_train_dataloader_lmdb, get_val_dataloader_lmdb

Key differences from dataloader.py:
  - No .scp / .npy files — reads from single LMDB
  - TextGrid strings returned in fa_path dict (backward-compat with tva_model.py)
  - Noisy audio features pre-computed, selected at read time
  - LMDB env lazy-initialized in __getitem__ (safe for num_workers > 0)
"""
import math
import os
import random
import numpy as np

import torch
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.nn.utils.rnn import pad_sequence
import torch.nn.functional as F

import lmdb
import msgpack
import msgpack_numpy

msgpack_numpy.patch()


# ============================================================
# Phoneme mapping (same as dataloader.py)
# ============================================================
_PHONEMES = ["<pad>"] + [
    'AA0', 'AA1', 'AA2', 'AE0', 'AE1', 'AE2', 'AH0', 'AH1', 'AH2', 'AO0',
    'AO1', 'AO2', 'AW0', 'AW1', 'AW2', 'AY0', 'AY1', 'AY2', 'B',   'CH',
    'D',   'DH',  'EH0', 'EH1', 'EH2', 'ER0', 'ER1', 'ER2', 'EY0', 'EY1',
    'EY2', 'F',   'G',   'HH',  'IH0', 'IH1', 'IH2', 'IY0', 'IY1', 'IY2',
    'JH',  'K',   'L',   'M',   'N',   'NG',  'OW0', 'OW1', 'OW2', 'OY0',
    'OY1', 'OY2', 'P',   'R',   'S',   'SH',  'T',   'TH',  'UH0', 'UH1',
    'UH2', 'UW',  'UW0', 'UW1', 'UW2', 'V',   'W',   'Y',   'Z',   'ZH',
    ' ',
]
_P2IDX = {p: idx for idx, p in enumerate(_PHONEMES)}


class LipReading2Dataset_LMDB(Dataset):
    """Feature-LMDB backed dataset.

    Replicates the exact same output interface as LipReading2Dataset:
    same tensor shapes, same masking logic, same return tuple format.
    """

    def __init__(self,
                 rank,
                 LOG,
                 lmdb_path,
                 train=True,
                 types='both',
                 prob_addNoise=0.5,
                 snr_list=None,
                 shared_snr=None,
                 seed=42,
                 video_encoder="cnn_resnet",
                 avhubert_lmdb_path=None,
                 max_test_samples=None):
        import time, os
        t_start = time.perf_counter()
        pid = os.getpid()
        # print(f"[TIMING] Dataset.__init__ start  pid={pid}  subset={os.path.basename(lmdb_path)}", flush=True)
        self.lmdb_path = lmdb_path
        self.train = train
        self.types = types
        self.prob_addNoise = prob_addNoise
        self.seed = seed
        self.snr_list = snr_list
        self._shared_snr = shared_snr
        self.video_encoder = video_encoder
        self.avhubert_lmdb_path = avhubert_lmdb_path

        self.sample_rate = 16000
        self.maxlen_text = 40
        self.maxlen_vide = 50
        self.maxlen_audi = 100
        self.rng = np.random.default_rng(self.seed)

        # Read keys + metadata from LMDB (brief open, then close)
        env = lmdb.open(lmdb_path, readonly=True, lock=False, subdir=True)
        with env.begin() as txn:
            self.keys = msgpack.unpackb(txn.get(b"__keys__"), raw=False, strict_map_key=False)
            snr_bytes = txn.get(b"__snr_list__")
            if snr_bytes:
                self.available_snrs = msgpack.unpackb(snr_bytes, raw=False, strict_map_key=False)
            else:
                self.available_snrs = []
        env.close()

        # 必修3: avhubert 模式下，用 avh LMDB 的 __keys__ 過濾，
        # 避免主 LMDB 有但 avh LMDB 缺的 pair 導致 getitem crash
        if self.video_encoder in ["avhubert", "avhubert_base"] and self.avhubert_lmdb_path:
            env_avh = lmdb.open(self.avhubert_lmdb_path, readonly=True, lock=False, subdir=True)
            with env_avh.begin() as txn_avh:
                avh_keys_bin = txn_avh.get(b"__keys__")
                if avh_keys_bin is not None:
                    avh_keys_set = set(msgpack.unpackb(avh_keys_bin, raw=False, strict_map_key=False))
                else:
                    avh_keys_set = set()
            env_avh.close()
            n_before = len(self.keys)
            self.keys = [k for k in self.keys if k in avh_keys_set]
            n_filtered = n_before - len(self.keys)
            if n_filtered > 0 and rank == 0 and LOG is not None:
                LOG.log(f"  [avhubert] Filtered {n_filtered} pairs missing from avh LMDB "
                        f"({n_before} → {len(self.keys)})")

        if max_test_samples is not None and len(self.keys) > max_test_samples:
            self.keys = self.keys[:max_test_samples]

        if rank == 0 and LOG is not None:
            LOG.log(f">> LMDB Dataset: {lmdb_path}, {len(self.keys)} pairs, "
                    f"train={train}, snr_list={snr_list}")

        # Lazy LMDB env (方針 C)
        self._env = None
        self._txn = None
        self._env_avh = None
        self._txn_avh = None
        self._first_get_logged = False
        self._last_logged_mode = None

        # print(f"[TIMING] Dataset.__init__ done   elapsed={time.perf_counter() - t_start:.2f}s  n_keys={len(self.keys)}", flush=True)

    def _ensure_env(self):
        if self._env is None:
            import time, os
            t_start = time.perf_counter()
            pid = os.getpid()
            # print(f"[TIMING] LMDB.open start  pid={pid}  path={os.path.basename(self.lmdb_path)}", flush=True)
            
            self._env = lmdb.open(
                self.lmdb_path, readonly=True, lock=False,
                readahead=False, meminit=False, subdir=True,
            )
            self._txn = self._env.begin(write=False, buffers=True)
            
            if self.video_encoder in ["avhubert", "avhubert_base"] and self.avhubert_lmdb_path:
                self._env_avh = lmdb.open(
                    self.avhubert_lmdb_path, readonly=True, lock=False,
                    readahead=False, meminit=False, subdir=True,
                )
                self._txn_avh = self._env_avh.begin(write=False, buffers=True)
            
            # print(f"[TIMING] LMDB.open done   elapsed={time.perf_counter() - t_start:.2f}s", flush=True)

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, idx):
        if not getattr(self, '_first_get_logged', True):
            import os
            # print(f"[TIMING] First __getitem__ called  pid={os.getpid()}  idx={idx}", flush=True)
            self._first_get_logged = True

        #print(f"start {idx}", flush=True)
        self._ensure_env()
        pair_id = self.keys[idx]

        raw = bytes(self._txn.get(pair_id.encode("ascii")))
        fd = msgpack.unpackb(raw, raw=False, strict_map_key=False)  # feature_data dict

        # =============================================
        # Text feature (same logic as dataloader.py)
        # =============================================
        anc_phn_list = fd["anc_phn_list"]
        anc_text_fea = torch.from_numpy(np.asarray(fd["anc_text_fea"]).copy())
        com_phn_list = fd["com_phn_list"]
        com_text_fea = torch.from_numpy(np.asarray(fd["com_text_fea"]).copy())

        # Handle empty phn_list (unlabeled subsets may have empty com_phn_list)
        anc_phn_idx = torch.tensor([_P2IDX.get(t, 0) for t in anc_phn_list]) if anc_phn_list else torch.zeros(1, dtype=torch.long)
        com_phn_idx = torch.tensor([_P2IDX.get(t, 0) for t in com_phn_list]) if com_phn_list else torch.zeros(1, dtype=torch.long)

        masktmp_anc = anc_phn_idx != 71
        masktmp_com = com_phn_idx != 71

        anc_phn_idx = anc_phn_idx[anc_phn_idx != 71]
        com_phn_idx = com_phn_idx[com_phn_idx != 71]

        len_anc = len(anc_phn_idx)
        len_com = len(com_phn_idx)

        anc_phn_idx = F.pad(anc_phn_idx, (0, self.maxlen_text - len_anc), "constant", 0)
        com_phn_idx = F.pad(com_phn_idx, (0, self.maxlen_text - len_com), "constant", 0)

        anc_text_fea = torch.masked_select(
            anc_text_fea, masktmp_anc.bool().unsqueeze(-1)
        ).view(-1, 256)
        com_text_fea = torch.masked_select(
            com_text_fea, masktmp_com.bool().unsqueeze(-1)
        ).view(-1, 256)

        anc_text_fea = F.pad(
            anc_text_fea, (0, 0, 0, self.maxlen_text - len_anc), "constant", 0
        ).float()
        com_text_fea = F.pad(
            com_text_fea, (0, 0, 0, self.maxlen_text - len_com), "constant", 0
        ).float()

        anc_text_mask = torch.ones((self.maxlen_text, 1))
        anc_text_mask[len_anc:, :] = 0
        com_text_mask = torch.ones((self.maxlen_text, 1))
        com_text_mask[len_com:, :] = 0

        # =============================================
        # Video feature
        # =============================================
        if self.video_encoder in ["avhubert", "avhubert_base"]:
            key_anc = f"{pair_id}:anc_vide_fea".encode("utf-8")
            key_com = f"{pair_id}:com_vide_fea".encode("utf-8")
            anc_vide_fea = torch.from_numpy(np.asarray(msgpack.unpackb(self._txn_avh.get(key_anc), object_hook=msgpack_numpy.decode)).copy()).float()
            com_vide_fea = torch.from_numpy(np.asarray(msgpack.unpackb(self._txn_avh.get(key_com), object_hook=msgpack_numpy.decode)).copy()).float()
        else:
            anc_vide_fea = torch.from_numpy(np.asarray(fd["anc_vide_fea"]).copy()).float()
            com_vide_fea = torch.from_numpy(np.asarray(fd["com_vide_fea"]).copy()).float()

        len_anc_lip = anc_vide_fea.shape[0]
        len_com_lip = com_vide_fea.shape[0]

        anc_vide_mask = torch.ones((self.maxlen_vide, 1))
        anc_vide_mask[len_anc_lip:, :] = 0
        com_vide_mask = torch.ones((self.maxlen_vide, 1))
        com_vide_mask[len_com_lip:, :] = 0

        # Video dimension fallback for T=0
        if self.video_encoder == "avhubert":
            D_v = 1024
        elif self.video_encoder == "avhubert_base":
            D_v = 768
        else:
            D_v = 256

        # Pad/truncate to maxlen_vide
        if len_anc_lip == 0:
            anc_vide_fea = torch.zeros((self.maxlen_vide, D_v))
        else:
            T_anc = anc_vide_fea.shape[0]
            C_anc = anc_vide_fea.shape[-1] if anc_vide_fea.ndim > 1 else D_v
            if T_anc < self.maxlen_vide:
                tmp = torch.zeros((self.maxlen_vide, C_anc))
                tmp[:T_anc, :] = anc_vide_fea.view(T_anc, C_anc)
                anc_vide_fea = tmp
            else:
                anc_vide_fea = anc_vide_fea[:self.maxlen_vide, :].view(self.maxlen_vide, C_anc)

        if len_com_lip == 0:
            com_vide_fea = torch.zeros((self.maxlen_vide, D_v))
        else:
            T_com = com_vide_fea.shape[0]
            C_com = com_vide_fea.shape[-1] if com_vide_fea.ndim > 1 else D_v
            if T_com < self.maxlen_vide:
                tmp = torch.zeros((self.maxlen_vide, C_com))
                tmp[:T_com, :] = com_vide_fea.view(T_com, C_com)
                com_vide_fea = tmp
            else:
                com_vide_fea = com_vide_fea[:self.maxlen_vide, :].view(self.maxlen_vide, C_com)

        # =============================================
        # Audio feature
        # =============================================
        anc_audi_fea = torch.from_numpy(np.asarray(fd["anc_audi_fea"]).copy()).float()

        noise_added = False
        snr_used = -999
        if self.train:
            if self.snr_list and self.rng.random(1)[0] <= self.prob_addNoise:
                noise_added = True
                snr_used = int(self.rng.choice(self.snr_list, replace=False))
                noisy_dict = fd["noisy_com_audi_feas"]
                
                # Check for key existence (some older LMDBs might use string keys or not have all SNRs)
                if snr_used not in noisy_dict:
                    if str(snr_used) in noisy_dict:
                        snr_used = str(snr_used)
                    elif str(snr_used).encode('utf-8') in noisy_dict:
                        snr_used = str(snr_used).encode('utf-8')
                    else:
                        raise KeyError(f"SNR {snr_used} not found in LMDB. Available keys: {list(noisy_dict.keys())}")
                
                com_audi_fea = torch.from_numpy(np.asarray(noisy_dict[snr_used]).copy()).float()
            else:
                com_audi_fea = torch.from_numpy(np.asarray(fd["com_audi_fea"]).copy()).float()
        else:
            # test / val mode: select SNR based on shared_snr
            if self._shared_snr is not None:
                with self._shared_snr.get_lock():
                    mode_code = self._shared_snr.value
                mode = "clean" if mode_code == -32768 else mode_code
            else:
                mode = "clean" if not self.snr_list else self.snr_list[0]

            if mode != getattr(self, '_last_logged_mode', None):
                import os
                # print(f"[SNR_SWITCH] pid={os.getpid()} now reading mode={mode}", flush=True)
                self._last_logged_mode = mode

            if mode == "clean":
                com_audi_fea = torch.from_numpy(np.asarray(fd["com_audi_fea"]).copy()).float()
            else:
                noisy_dict = fd.get("noisy_com_audi_feas", {})
                snr_used = int(mode)
                if snr_used in noisy_dict:
                    com_audi_fea = torch.from_numpy(np.asarray(noisy_dict[snr_used]).copy()).float()
                else:
                    raise KeyError(f"Missing SNR {snr_used} in pair {pair_id}. Run check script.")

        # Audio mask (from stored frame count)
        n_anc_frames = fd["anc_audi_len"]
        n_com_frames = fd["com_audi_len"]
        n_anc_capped = min(n_anc_frames, self.maxlen_audi * 20 * 160)
        n_com_capped = min(n_com_frames, self.maxlen_audi * 20 * 160)
        k_anc = math.ceil(n_anc_capped / 320)
        k_com = math.ceil(n_com_capped / 320)
        anc_audi_mask = torch.ones((self.maxlen_audi, 1))
        anc_audi_mask[k_anc:, :] = 0
        com_audi_mask = torch.ones((self.maxlen_audi, 1))
        com_audi_mask[k_com:, :] = 0

        # =============================================
        # TextGrid strings (returned in fa_path position)
        # =============================================
        anc_tg_str = fd["anc_textgrid_str"]
        com_tg_str = fd["com_textgrid_str"]

        # =============================================
        # Label (safe defaults for unlabeled subsets)
        # =============================================
        label = fd.get("label", 0)

        if self.train:
            if noise_added:
                clean_com_audi_fea = torch.from_numpy(
                    np.asarray(fd["com_audi_fea"]).copy()
                ).float()
            else:
                clean_com_audi_fea = com_audi_fea
        else:
            if mode == "clean":
                clean_com_audi_fea = com_audi_fea
            else:
                clean_com_audi_fea = torch.from_numpy(
                    np.asarray(fd["com_audi_fea"]).copy()
                ).float()

        datatype = fd.get("type", "easy_negative")
        if datatype in ("diffspk_positive", "positive"):
            label_3 = 1
        elif datatype in ("diffspk_easyneg", "easy_negative"):
            label_3 = 0
        elif datatype in ("diffspk_hardneg", "hard_negative"):
            label_3 = 2
        else:
            label_3 = 0

        return (anc_audi_fea, anc_audi_mask, com_audi_fea, com_audi_mask,
                anc_phn_idx, anc_text_fea, anc_text_mask,
                com_phn_idx, com_text_fea, com_text_mask,
                anc_vide_fea, anc_vide_mask, com_vide_fea, com_vide_mask,
                anc_tg_str, com_tg_str,
                label, clean_com_audi_fea, label_3,
                pair_id, snr_used)


# ============================================================
# Collater (same interface as CollaterTrain in dataloader.py)
# ============================================================
class CollaterTrainLMDB:
    def __init__(self, train=True):
        self.train = train

    def __call__(self, sample_batch):
        data = {}
        meta = {}
        fa_path = {}

        anc_audi_fea  = [x[0]  for x in sample_batch]
        anc_audi_mask = [x[1]  for x in sample_batch]
        com_audi_fea  = [x[2]  for x in sample_batch]
        com_audi_mask = [x[3]  for x in sample_batch]
        anc_phn_list  = [x[4]  for x in sample_batch]
        anc_text_fea  = [x[5]  for x in sample_batch]
        anc_text_mask = [x[6]  for x in sample_batch]
        com_phn_list  = [x[7]  for x in sample_batch]
        com_text_fea  = [x[8]  for x in sample_batch]
        com_text_mask = [x[9]  for x in sample_batch]
        anc_vide_fea  = [x[10] for x in sample_batch]
        anc_vide_mask = [x[11] for x in sample_batch]
        com_vide_fea  = [x[12] for x in sample_batch]
        com_vide_mask = [x[13] for x in sample_batch]

        anc_fa_path   = [x[14] for x in sample_batch]  # textgrid strings
        com_fa_path   = [x[15] for x in sample_batch]
        label         = [x[16] for x in sample_batch]
        
        # snr_used is the last element
        snr_used      = [x[-1] for x in sample_batch]

        anc_audi_fea  = pad_sequence(anc_audi_fea,  batch_first=True, padding_value=0.0)
        anc_audi_mask = pad_sequence(anc_audi_mask, batch_first=True, padding_value=0.0)
        com_audi_fea  = pad_sequence(com_audi_fea,  batch_first=True, padding_value=0.0)
        com_audi_mask = pad_sequence(com_audi_mask, batch_first=True, padding_value=0.0)
        anc_phn_list  = pad_sequence(anc_phn_list,  batch_first=True, padding_value=0.0)
        anc_text_fea  = pad_sequence(anc_text_fea,  batch_first=True, padding_value=0.0)
        anc_text_mask = pad_sequence(anc_text_mask, batch_first=True, padding_value=0.0)
        com_phn_list  = pad_sequence(com_phn_list,  batch_first=True, padding_value=0.0)
        com_text_fea  = pad_sequence(com_text_fea,  batch_first=True, padding_value=0.0)
        com_text_mask = pad_sequence(com_text_mask, batch_first=True, padding_value=0.0)
        anc_vide_fea  = pad_sequence(anc_vide_fea,  batch_first=True, padding_value=0.0)
        anc_vide_mask = pad_sequence(anc_vide_mask, batch_first=True, padding_value=0.0)
        com_vide_fea  = pad_sequence(com_vide_fea,  batch_first=True, padding_value=0.0)
        com_vide_mask = pad_sequence(com_vide_mask, batch_first=True, padding_value=0.0)

        label = torch.tensor(label)

        data['anc_audi_fea']  = anc_audi_fea
        data['anc_audi_mask'] = anc_audi_mask
        data['com_audi_fea']  = com_audi_fea
        data['com_audi_mask'] = com_audi_mask
        data['anc_phn_list']  = anc_phn_list
        data['anc_text_fea']  = anc_text_fea
        data['anc_text_mask'] = anc_text_mask
        data['com_phn_list']  = com_phn_list
        data['com_text_fea']  = com_text_fea
        data['com_text_mask'] = com_text_mask
        data['anc_vide_fea']  = anc_vide_fea
        data['anc_vide_mask'] = anc_vide_mask
        data['com_vide_fea']  = com_vide_fea
        data['com_vide_mask'] = com_vide_mask

        # TextGrid strings — same key names as original for backward compat
        fa_path['anc_fa_path'] = anc_fa_path
        fa_path['com_fa_path'] = com_fa_path

        meta['label'] = label

        # pair_id (always second to last in sample tuple)
        pair_ids = [x[-2] for x in sample_batch]
        meta['pair_id'] = pair_ids
        meta['snr_used'] = torch.tensor(snr_used)
        clean_com_audi_fea = [x[17] for x in sample_batch]
        clean_com_audi_fea = pad_sequence(
            clean_com_audi_fea, batch_first=True, padding_value=0.0
        )
        data['clean_com_audi_fea'] = clean_com_audi_fea

        label_3 = [x[18] for x in sample_batch]
        label_3 = torch.tensor(label_3)
        meta['label_3'] = label_3

        return data, meta, fa_path


# ============================================================
# DataLoader factory functions
# ============================================================
def get_train_dataloader_lmdb(args, LOG, snr_list):
    train_subset = getattr(args, 'train_csv', 'train')
    if train_subset.endswith('.csv'):
        train_subset = train_subset[:-4]
    
    lmdb_path = os.path.join(args.lmdb_dir, f"features_{train_subset}")
    dataset = LipReading2Dataset_LMDB(
        rank=args.gpu_global_rank, LOG=LOG,
        lmdb_path=lmdb_path, train=True,
        prob_addNoise=args.prob_addNoise,
        snr_list=snr_list, seed=args.seed,
        video_encoder=getattr(args, "video_encoder", "cnn_resnet"),
        avhubert_lmdb_path=os.path.join(args.avhubert_lmdb_dir, f"features_{train_subset}") if getattr(args, "video_encoder", "cnn_resnet") in ["avhubert", "avhubert_base"] else None,
    )
    sampler = DistributedSampler(
        dataset,
        num_replicas=torch.cuda.device_count(),
        rank=torch.cuda.current_device(),
    )
    kwargs = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "collate_fn": CollaterTrainLMDB(train=True),
        "shuffle": False,
        "sampler": sampler,
        "pin_memory": False,
    }
    if args.num_workers > 0:
        kwargs["multiprocessing_context"] = "spawn"
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2
    return DataLoader(dataset, **kwargs)


def get_val_dataloader_lmdb(args, LOG, subset_name, snr_list=None, shared_snr=None):
    """subset_name: 'eval_seen', 'eval_unseen', 'dev_seen', 'dev_unseen'."""
    lmdb_path = os.path.join(args.lmdb_dir, f"features_{subset_name}")
    dataset = LipReading2Dataset_LMDB(
        rank=args.gpu_global_rank, LOG=LOG,
        lmdb_path=lmdb_path, train=False,
        prob_addNoise=args.prob_addNoise,
        snr_list=snr_list, shared_snr=shared_snr, seed=42,
        video_encoder=getattr(args, "video_encoder", "cnn_resnet"),
        avhubert_lmdb_path=os.path.join(args.avhubert_lmdb_dir, f"features_{subset_name}") if getattr(args, "video_encoder", "cnn_resnet") in ["avhubert", "avhubert_base"] else None,
    )
    kwargs = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "collate_fn": CollaterTrainLMDB(train=False),
        "shuffle": False,
        "pin_memory": False,
    }
    if args.num_workers > 0:
        kwargs["multiprocessing_context"] = "spawn"
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2
    return DataLoader(dataset, **kwargs)


def get_test_dataloader_lmdb(args, subset_name, snr_list=None, shared_snr=None, max_test_samples=None):
    """For test.py which doesn't pass LOG."""
    lmdb_path = os.path.join(args.lmdb_dir, f"features_{subset_name}")
    dataset = LipReading2Dataset_LMDB(
        rank=0, LOG=None,
        lmdb_path=lmdb_path, train=False,
        prob_addNoise=getattr(args, 'prob_addNoise', 0.5),
        snr_list=snr_list, shared_snr=shared_snr, seed=42, max_test_samples=max_test_samples,
        video_encoder=getattr(args, "video_encoder", "cnn_resnet"),
        avhubert_lmdb_path=os.path.join(args.avhubert_lmdb_dir, f"features_{subset_name}") if getattr(args, "video_encoder", "cnn_resnet") in ["avhubert", "avhubert_base"] else None,
    )
    kwargs = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "collate_fn": CollaterTrainLMDB(train=False),
        "shuffle": False,
        "pin_memory": False,
    }
    if args.num_workers > 0:
        kwargs["multiprocessing_context"] = "spawn"
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2
    return DataLoader(dataset, **kwargs)
