import json
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset
from tqdm import tqdm
from mapping import persona_list, mbti2idx
from augmentation import train_transform
from PIL import Image
import pickle
import lmdb


class MBTI_Dataset(Dataset):
    def __init__(self, txt_file, json_file, add_aug, is_train):
        self.is_train = is_train
        self.img2pid_dict, self.pid2persona = self.load_file(txt_file, json_file)
        self.img2idx = list(self.img2pid_dict.keys())
        self.pid2fr = {}
        fr_idx = 0
        for pid in self.pid2persona.keys():
            self.pid2fr[pid] = fr_idx
            fr_idx += 1
        
        self.add_aug = add_aug
        if add_aug:
            print('add augmentation')
            self.trans = train_transform
    
    def load_file(self, txt_file, json_file):
        pid_set = set()
        with open(txt_file, 'r') as f:
            for line in f.readlines():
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
            
            # map image to pid
            for img in val['img_list']:
                img2pid_dict[img] = key
            
            # map pid to persona
            persona_dict = {}
            for p_type in persona_list:
                persona_dict[p_type] = val[p_type]
            persona_dict['mbti'] = val['mbti']
            persona_dict['vote_num'] = val['vote_num']
            persona_dict['mbti_percent'] = val['mbti_percent']
            if self.is_train:
                persona_dict['ie_useful'] = val['ie_useful']
                persona_dict['sn_useful'] = val['sn_useful']
                persona_dict['ft_useful'] = val['ft_useful']
                persona_dict['jp_useful'] = val['jp_useful']
            pid2persona[key] = persona_dict
        print(f"Load {len(pid2persona)} persons with {len(img2pid_dict)} images.")

        return img2pid_dict, pid2persona

        
    def __len__(self):
        return len(self.img2idx)
    
    def __getitem__(self, index):
        img_path = self.img2idx[index]
        pid = self.img2pid_dict[img_path]
        persona_data = self.pid2persona[pid]
        fr_idx = self.pid2fr[pid]

        bgr = cv2.imread(img_path)
        if self.add_aug:
            rgb = Image.fromarray(bgr[:,:,::-1])
            aug_rgb = self.trans(rgb)
            bgr = np.array(aug_rgb)[:,:,::-1]
        bgr = bgr.astype(np.float32)

        bgr = ((bgr / 255.0) - 0.5) / 0.5
        bgr_tensor = torch.from_numpy(bgr).permute(2,0,1)  # (C, H, W)

        mbti = mbti2idx[persona_data['mbti']]

        return (bgr_tensor, 
                persona_data['I'], persona_data['E'], persona_data['S'], persona_data['N'], 
                persona_data['F'], persona_data['T'], persona_data['J'], persona_data['P'], 
                mbti, persona_data['mbti_percent'], persona_data['vote_num'], fr_idx, 
                persona_data['ie_useful'], persona_data['sn_useful'], persona_data['ft_useful'], persona_data['jp_useful']
        ) if self.is_train else (bgr_tensor, 
                persona_data['I'], persona_data['E'], persona_data['S'], persona_data['N'], 
                persona_data['F'], persona_data['T'], persona_data['J'], persona_data['P'], 
                mbti, persona_data['mbti_percent'], persona_data['vote_num'], fr_idx
        )

class MBTI_LMDB_Dataset(Dataset):
    def __init__(self, lmdb_path, embed_file, img2idx_file, add_aug, is_train):
        self.lmdb_path = lmdb_path
        self.add_aug = add_aug
        self.is_train = is_train
        self.env = None
        self.txn = None

        self.img2idx_dict = {}
        with open(img2idx_file, 'r') as f:
            for line in f.readlines():
                img_path, idx = line.strip().split(' ')
                idx = int(idx)
                self.img2idx_dict[img_path] = idx
        self.embed = torch.load(embed_file)


        if self.add_aug:
            print('add augmentation')
            self.trans = train_transform

        env = lmdb.open(
            self.lmdb_path,
            subdir=False,
            readonly=True,
            lock=False,
            readahead=False,
            meminit=False,
        )
        with env.begin(write=False) as txn:
            self.length = int(txn.get(b"__len__").decode("ascii"))
        env.close()

    def _init_db(self):
        if self.env is None:
            self.env = lmdb.open(
                self.lmdb_path,
                subdir=False,
                readonly=True,
                lock=False,
                readahead=False,
                meminit=False,
            )
            self.txn = self.env.begin(write=False)

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        self._init_db()

        key = f"{index:09d}".encode("ascii")
        byteflow = self.txn.get(key)
        if byteflow is None:
            raise IndexError(f"Index {index} not found in LMDB.")

        record = pickle.loads(byteflow)

        img_bytes = record["img_bytes"]
        img_path = record["img_path"]
        pid = record["pid"]
        fr_idx = record["fr_idx"]
        persona_data = record["persona_data"]

        embedding = self.embed[self.img2idx_dict[img_path]]
        embedding = embedding.float()

        img_np = np.frombuffer(img_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(img_np, cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Failed to decode image: {img_path}")

        if self.add_aug:
            rgb = Image.fromarray(bgr[:, :, ::-1])
            aug_rgb = self.trans(rgb)
            bgr = np.array(aug_rgb)[:, :, ::-1]

        bgr = bgr.astype(np.float32)
        bgr = ((bgr / 255.0) - 0.5) / 0.5
        bgr_tensor = torch.from_numpy(bgr).permute(2, 0, 1)

        mbti = mbti2idx[persona_data['mbti']]

        if self.is_train:
            out = (
                bgr_tensor,
                persona_data['I'], persona_data['E'],
                persona_data['S'], persona_data['N'],
                persona_data['F'], persona_data['T'],
                persona_data['J'], persona_data['P'],
                mbti,
                persona_data['mbti_percent'],
                persona_data['vote_num'],
                fr_idx,
                persona_data['ie_useful'],
                persona_data['sn_useful'],
                persona_data['ft_useful'],
                persona_data['jp_useful'], 
                embedding
            )
        else:
            out = (
                bgr_tensor,
                persona_data['I'], persona_data['E'],
                persona_data['S'], persona_data['N'],
                persona_data['F'], persona_data['T'],
                persona_data['J'], persona_data['P'],
                mbti,
                persona_data['mbti_percent'],
                persona_data['vote_num'],
                fr_idx, embedding
            )

        return out
