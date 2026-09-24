import lmdb
import msgpack
import msgpack_numpy
msgpack_numpy.patch()

def test_lmdb_counts(lmdb_path):
    env = lmdb.open(lmdb_path, readonly=True, lock=False)
    anc_set = set()
    com_set = set()
    anc_raw_set = set()
    
    with env.begin() as txn:
        keys_raw = txn.get(b"__keys__")
        keys = msgpack.unpackb(bytes(keys_raw), raw=False, strict_map_key=False)
        for k in keys:
            raw = txn.get(k.encode("ascii"))
            fd = msgpack.unpackb(bytes(raw), raw=False, strict_map_key=False)
            
            anc = fd.get("anc_phn_list")
            com = fd.get("com_phn_list")
            
            if anc is not None:
                if hasattr(anc, "tolist"): anc = anc.tolist()
                anc_raw_set.add(tuple(anc))
                anc_set.add(tuple(p for p in anc if p not in (0, 71)))
            if com is not None:
                if hasattr(com, "tolist"): com = com.tolist()
                com_set.add(tuple(p for p in com if p not in (0, 71)))
                
    print(f"Path: {lmdb_path}")
    print(f"  anc raw set: {len(anc_raw_set)}")
    print(f"  anc clean set: {len(anc_set)}")
    print(f"  com clean set: {len(com_set)}")
    print(f"  anc+com clean set: {len(anc_set | com_set)}")

test_lmdb_counts("./local_data/lmdb_lip_roi/features_eval_seen")
test_lmdb_counts("./local_data/lmdb_lip_roi/features_eval_unseen")
