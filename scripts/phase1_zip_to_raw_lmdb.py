#!/usr/bin/env python3
"""Phase 1: Convert dataset zip archives to raw-LMDB.

Run from MISP-QEKS/:
    python3 scripts/phase1_zip_to_raw_lmdb.py

Each subset zip (train.zip, eval_seen.zip, ...) is converted to a single
raw-LMDB at  local_data/lmdb/raw_{subset}/.

Architecture:
    - N reader workers (multiprocessing) each open their own ZipFile
    - 1 feeder thread pushes pair_ids to task_queue
    - Main thread acts as LMDB writer, batched commit every COMMIT_EVERY pairs
    - result_queue has bounded maxsize to limit memory

Key format in LMDB:
    b'pair_000001:wav_anc'  →  raw wav bytes
    b'pair_000001:wav_com'  →  raw wav bytes
    b'pair_000001:mp4_anc'  →  raw mp4 bytes
    b'pair_000001:mp4_com'  →  raw mp4 bytes
    b'pair_000001:tg_anc'   →  TextGrid utf-8 bytes
    b'pair_000001:tg_com'   →  TextGrid utf-8 bytes
    b'pair_000001:label'    →  label txt utf-8 bytes
Metadata:
    b'__keys__'    →  msgpack list of pair_id strings
    b'__count__'   →  msgpack int
    b'__subset__'  →  utf-8 string
"""
import csv
import os
import sys
import zipfile
import threading
import multiprocessing as mp
from tqdm import tqdm

import lmdb
import msgpack

# ============================================================
# Configuration
# ============================================================
DATASET_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "dataset"
)
OUTPUT_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "local_data"
)
EVAL_DIR = DATASET_DIR  # external csv location

NUM_READERS = 8  # number of zip reader processes
MAP_SIZE = 100 * 1024 ** 3  # 100 GB virtual address per subset
COMMIT_EVERY = 5000
RESULT_QUEUE_MAXSIZE = 2000

# ============================================================
# Subset configuration
# ============================================================
# Each subset defines which file types exist in the zip.
# Labeled subsets have the full set; unlabeled subsets use external csv.
SUBSET_CONFIG = {
    # Labeled subsets (existing behavior, unchanged)
    "train":       {"has_wav": True, "has_fa": True, "has_label": True, "csv_path": None},
    "dev_seen":    {"has_wav": True, "has_fa": True, "has_label": True, "csv_path": None},
    "dev_unseen":  {"has_wav": True, "has_fa": True, "has_label": True, "csv_path": None},
    "eval_seen":   {"has_wav": True, "has_fa": True, "has_label": True, "csv_path": None},
    "eval_unseen": {"has_wav": True, "has_fa": True, "has_label": True, "csv_path": None},
    # Unlabeled subsets (competition use)
    "eval_seen_unlabeled":   {"has_wav": True, "has_fa": False, "has_label": False,
                              "csv_path": os.path.join(EVAL_DIR, "eval_seen_enroll_text.csv")},
    "eval_unseen_unlabeled": {"has_wav": True, "has_fa": False, "has_label": False,
                              "csv_path": os.path.join(EVAL_DIR, "eval_unseen_enroll_text.csv")},
}

# Which subsets to process (edit this list to control what runs)
SUBSETS = ["dev_seen", "dev_unseen"]


# ============================================================
# Worker: reads files from zip, puts bytes into result_queue
# ============================================================
def reader_worker(zip_path, subset, config, csv_map, task_q, result_q):
    """Each worker opens its own ZipFile.

    Args:
        config: dict with has_wav / has_fa / has_label flags
        csv_map: dict pair_id -> enroll_txt (only used if not has_label)
    """
    z = zipfile.ZipFile(zip_path, "r")
    while True:
        pair_id = task_q.get()
        if pair_id is None:  # poison pill
            result_q.put(None)
            z.close()
            return
        try:
            entries = {}
            # mp4: always present
            entries["mp4_anc"] = z.read(f"mp4/{pair_id}_enroll.mp4")
            entries["mp4_com"] = z.read(f"mp4/{pair_id}_query.mp4")
            # wav: based on config
            if config["has_wav"]:
                entries["wav_anc"] = z.read(f"wav/{pair_id}_enroll.wav")
                entries["wav_com"] = z.read(f"wav/{pair_id}_query.wav")
            # fa (TextGrid): based on config
            if config["has_fa"]:
                entries["tg_anc"] = z.read(f"fa/{pair_id}_enroll.TextGrid")
                entries["tg_com"] = z.read(f"fa/{pair_id}_query.TextGrid")
            # label: based on config
            if config["has_label"]:
                entries["label"] = z.read(f"label/{pair_id}.txt")
            else:
                # Synthesize label from csv enroll_txt
                # query_txt left empty, label=0 placeholder (inference won't use it)
                enroll_txt = csv_map.get(pair_id, "")
                synthetic = f"enrollment:{enroll_txt}\tquery:\tlabel:0".encode("utf-8")
                entries["label"] = synthetic
            result_q.put((pair_id, entries))
        except KeyError as e:
            # Missing file in zip — log and skip
            result_q.put((pair_id, None, str(e)))


# ============================================================
# Writer: single-threaded LMDB writer in main process
# ============================================================
def lmdb_writer(env, result_q, total, num_workers, failed_log_path):
    pbar = tqdm(total=total, desc="Writing LMDB", unit="pair", ncols=100)
    txn = env.begin(write=True)
    n_written = 0
    n_failed = 0
    poison_count = 0
    keys_list = []
    failed_pairs = []

    while True:
        item = result_q.get()
        if item is None:
            poison_count += 1
            if poison_count >= num_workers:
                break
            continue

        if len(item) == 3:
            # Failed pair: (pair_id, None, error_msg)
            pair_id, _, err = item
            n_failed += 1
            failed_pairs.append(f"{pair_id}\t{err}")
            pbar.update(1)
            continue

        pair_id, entries = item
        for suffix, value_bytes in entries.items():
            key = f"{pair_id}:{suffix}".encode("ascii")
            txn.put(key, value_bytes)
        keys_list.append(pair_id)
        n_written += 1
        pbar.update(1)

        if n_written % COMMIT_EVERY == 0:
            txn.commit()
            txn = env.begin(write=True)

    # Final commit + metadata
    txn.put(b"__keys__", msgpack.packb(keys_list, use_bin_type=True))
    txn.put(b"__count__", msgpack.packb(n_written))
    txn.commit()
    pbar.close()

    print(f"  Written: {n_written:,}  |  Failed: {n_failed:,}")

    if failed_pairs:
        with open(failed_log_path, "w") as f:
            f.write("\n".join(failed_pairs) + "\n")
        print(f"  Failed pairs logged to: {failed_log_path}")


# ============================================================
# Main: process each subset
# ============================================================
def process_subset(subset):
    config = SUBSET_CONFIG[subset]
    zip_path = os.path.join(DATASET_DIR, f"{subset}.zip")
    lmdb_path = os.path.join(OUTPUT_DIR, "lmdb", f"raw_{subset}")
    failed_log_path = os.path.join(OUTPUT_DIR, "lmdb", f"failed_pairs_{subset}.txt")

    if not os.path.exists(zip_path):
        print(f"  SKIP: {zip_path} not found")
        return

    # Check if already completed
    if os.path.exists(os.path.join(lmdb_path, "data.mdb")):
        try:
            env = lmdb.open(lmdb_path, readonly=True, lock=False, subdir=True)
            with env.begin() as txn:
                keys_bytes = txn.get(b"__keys__")
            env.close()
            if keys_bytes is not None:
                existing = len(msgpack.unpackb(keys_bytes, raw=False))
                print(f"  SKIP: already completed ({existing:,} pairs)")
                return
        except Exception:
            pass  # corrupted, redo

    os.makedirs(lmdb_path, exist_ok=True)

    # 1. Scan zip for pair_ids
    print("  Scanning zip for pair_ids...")
    with zipfile.ZipFile(zip_path, "r") as z:
        names = z.namelist()
    if config["has_label"]:
        # Derive pair_ids from label/*.txt
        pair_ids = sorted({
            os.path.basename(n)[:-4]
            for n in names
            if n.startswith("label/") and n.endswith(".txt")
        })
    else:
        # Unlabeled: derive pair_ids from wav/*_enroll.wav
        pair_ids = sorted({
            os.path.basename(n)[:-len("_enroll.wav")]
            for n in names
            if n.endswith("_enroll.wav")
        })
    print(f"  Found {len(pair_ids):,} pairs")

    # 2. Load csv_map (if unlabeled subset)
    csv_map = {}
    if config["csv_path"]:
        if not os.path.exists(config["csv_path"]):
            print(f"  WARNING: csv not found at {config['csv_path']}")
        else:
            with open(config["csv_path"], "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    pair_key = row["id"]
                    csv_map[pair_key] = row["enroll_txt"]
            print(f"  Loaded {len(csv_map):,} enroll texts from csv")
            # Sanity check: csv vs zip pair_ids consistency
            zip_set = set(pair_ids)
            csv_set = set(csv_map.keys())
            missing_in_csv = zip_set - csv_set
            missing_in_zip = csv_set - zip_set
            if missing_in_csv:
                print(f"  WARNING: {len(missing_in_csv)} pair_ids in zip but missing from csv")
                print(f"    Sample: {list(missing_in_csv)[:5]}")
            if missing_in_zip:
                print(f"  WARNING: {len(missing_in_zip)} pair_ids in csv but missing from zip")

    # 3. Setup queues + workers (pass config + csv_map)
    task_q = mp.Queue(maxsize=NUM_READERS * 4)
    result_q = mp.Queue(maxsize=RESULT_QUEUE_MAXSIZE)
    workers = [
        mp.Process(
            target=reader_worker,
            args=(zip_path, subset, config, csv_map, task_q, result_q),
        )
        for _ in range(NUM_READERS)
    ]
    for w in workers:
        w.start()

    # 4. Feeder thread
    def feeder():
        for pid in pair_ids:
            task_q.put(pid)
        for _ in workers:
            task_q.put(None)  # poison pill

    feeder_thread = threading.Thread(target=feeder, daemon=True)
    feeder_thread.start()

    # 5. Main thread = LMDB writer
    env = lmdb.open(
        lmdb_path,
        map_size=MAP_SIZE,
        subdir=True,
        meminit=False,
        writemap=False,
    )

    # Store subset name
    with env.begin(write=True) as txn:
        txn.put(b"__subset__", subset.encode("utf-8"))

    lmdb_writer(env, result_q, total=len(pair_ids), num_workers=NUM_READERS,
                failed_log_path=failed_log_path)
    env.close()

    for w in workers:
        w.join(timeout=30)

    print(f"  Done: {lmdb_path}")


def main():
    print("=" * 60)
    print("Phase 1: Zip → Raw LMDB")
    print("=" * 60)
    print(f"Dataset dir : {DATASET_DIR}")
    print(f"Output dir  : {OUTPUT_DIR}")
    print(f"Subsets      : {SUBSETS}")
    print(f"Num readers  : {NUM_READERS}")
    print()

    for subset in SUBSETS:
        print(f"\n{'─' * 60}")
        print(f"Subset: {subset}")
        print(f"{'─' * 60}")
        process_subset(subset)

    print("\n" + "=" * 60)
    print("Phase 1 complete!")
    print("Next: run  python3 scripts/verify_phase1.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
