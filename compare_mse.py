import lmdb, msgpack, numpy as np

try:
    # Check LMDB
    env = lmdb.open("./local_data/lmdb_lip_roi/features_train", readonly=True)
    txn = env.begin()
    keys = msgpack.loads(txn.get(b"__keys__"))

    lmdb_mses = []
    for k in keys[:50]:
        v = txn.get(k)
        data = msgpack.loads(v)
        clean = np.array(data['com_audi_fea'])
        noisy_dict = data.get('noisy_com_audi_feas', {})
        for snr, noisy in noisy_dict.items():
            noisy = np.array(noisy)
            lmdb_mses.append(np.mean((clean - noisy)**2))

    print(f"LMDB (lip_ROI_fixed) average MSE between clean and noisy: {np.mean(lmdb_mses)}")
except Exception as e:
    print("LMDB check failed:", e)

try:
    # Check NPY
    import glob
    npy_files = glob.glob("/datas/store163/minghsiand/MISP/MISP-QEKS/local_data/dataset_list/*train.scp")
    if npy_files:
        with open(npy_files[0]) as f:
            npy_paths = [line.strip() for line in f.readlines()][:50]
        
        npy_mses = []
        for path in npy_paths:
            try:
                feature_data = np.load(path, allow_pickle=True).item()
                clean_path = feature_data['com_audi_fea_path']
                clean = np.load(clean_path).squeeze(0)
                for snr in [3, 6, 9]:
                    noisy_path = clean_path.replace('/wav/', f'/wav_{snr}db/')
                    noisy = np.load(noisy_path).squeeze(0)
                    npy_mses.append(np.mean((clean - noisy)**2))
            except Exception as e:
                pass
        if npy_mses:
            print(f"NPY (train_fixed) average MSE between clean and noisy: {np.mean(npy_mses)}")
except Exception as e:
    print("NPY check failed:", e)
