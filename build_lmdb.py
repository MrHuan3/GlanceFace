import os
import json
import cv2
import lmdb
import pickle
from tqdm import tqdm

persona_list = ['I', 'E', 'S', 'N', 'F', 'T', 'J', 'P']


def dumps_data(obj):
    return pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)


def load_meta(txt_file, json_file, is_train):
    pid_set = set()
    with open(txt_file, 'r') as f:
        for line in f:
            pid = line.strip()
            pid_set.add(pid)
    print(f"Load {len(pid_set)} persons from {txt_file}.")

    with open(json_file, 'r') as f:
        json_dict = json.load(f)
    print(f"Load personas from {json_file}")

    img2pid_dict = {}
    pid2persona = {}

    for key, val in json_dict.items():
        if key not in pid_set:
            continue

        for img in val['img_list']:
            img2pid_dict[img] = key

        persona_dict = {}
        for p_type in persona_list:
            persona_dict[p_type] = val[p_type]
        persona_dict['mbti'] = val['mbti']
        persona_dict['vote_num'] = val['vote_num']
        persona_dict['mbti_percent'] = val['mbti_percent']

        if is_train:
            persona_dict['ie_useful'] = val['ie_useful']
            persona_dict['sn_useful'] = val['sn_useful']
            persona_dict['ft_useful'] = val['ft_useful']
            persona_dict['jp_useful'] = val['jp_useful']

        pid2persona[key] = persona_dict

    pid2fr = {}
    fr_idx = 0
    for pid in pid2persona.keys():
        pid2fr[pid] = fr_idx
        fr_idx += 1

    print(f"Load {len(pid2persona)} persons with {len(img2pid_dict)} images.")
    return img2pid_dict, pid2persona, pid2fr


def estimate_map_size(img_paths, extra_ratio=1.3):
    total_bytes = 0
    for p in tqdm(img_paths, desc="Estimating LMDB size"):
        if os.path.exists(p):
            total_bytes += os.path.getsize(p)
    total_bytes = int(total_bytes * extra_ratio + 1024**3)  # +1GB buffer
    return total_bytes


def build_lmdb(txt_file, json_file, lmdb_path, is_train=True, map_size=None):
    img2pid_dict, pid2persona, pid2fr = load_meta(txt_file, json_file, is_train)
    img_paths = list(img2pid_dict.keys())

    if map_size is None:
        map_size = estimate_map_size(img_paths)
    print(f"LMDB map_size = {map_size / (1024**3):.2f} GB")

    os.makedirs(os.path.dirname(lmdb_path), exist_ok=True) if os.path.dirname(lmdb_path) else None

    env = lmdb.open(
        lmdb_path,
        map_size=map_size,
        subdir=False,
        readonly=False,
        meminit=False,
        map_async=True,
    )

    txn = env.begin(write=True)

    valid_count = 0
    for idx, img_path in enumerate(tqdm(img_paths, desc="Building LMDB")):

        with open(img_path, "rb") as f:
            img_bytes = f.read()

        pid = img2pid_dict[img_path]
        record = {
            "img_bytes": img_bytes,
            "img_path": img_path,
            "pid": pid,
            "fr_idx": pid2fr[pid],
            "persona_data": pid2persona[pid],
        }

        key = f"{valid_count:09d}".encode("ascii")
        txn.put(key, dumps_data(record))
        valid_count += 1

        if valid_count % 1000 == 0:
            txn.commit()
            txn = env.begin(write=True)

    txn.put(b"__len__", str(valid_count).encode("ascii"))
    txn.commit()
    env.sync()
    env.close()

    print(f"LMDB saved to: {lmdb_path}")
    print(f"Valid samples: {valid_count}")


if __name__ == "__main__":
    txt_file = 'test_vote100_margin85.lst'
    json_file = 'label_vote100_margin85.json'
    lmdb_path = "test_vote100_margin85.lmdb"

    build_lmdb(
        txt_file=txt_file,
        json_file=json_file,
        lmdb_path=lmdb_path,
        is_train=False,
        map_size=None,
    )