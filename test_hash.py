import hashlib
import lmdb
import msgpack

raw_lmdb_path = '/datas/store163/minghsiand/MISP/MISP-QEKS/local_data/lmdb/raw_eval_seen'
env = lmdb.open(raw_lmdb_path, readonly=True, lock=False, subdir=True)
txn = env.begin()
pair_ids = msgpack.unpackb(txn.get(b'__keys__'), raw=False)[:1000]

anc_hashes = set()
com_hashes = set()

for pid in pair_ids:
    anc = bytes(txn.get(f"{pid}:mp4_anc".encode("ascii")))
    com = bytes(txn.get(f"{pid}:mp4_com".encode("ascii")))
    anc_hashes.add(hashlib.md5(anc).hexdigest())
    com_hashes.add(hashlib.md5(com).hexdigest())

print(f"Sampled {len(pair_ids)} pairs.")
print(f"Unique anc videos: {len(anc_hashes)}")
print(f"Unique com videos: {len(com_hashes)}")
