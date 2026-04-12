import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from dataset import MBTI_Dataset, MBTI_LMDB_Dataset
# from net import build_model
from baseline_net import build_model
import random
import numpy as np
from tqdm import tqdm
from collections import defaultdict
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report,
    log_loss,
    top_k_accuracy_score, 
    roc_auc_score
)
from mapping import idx2mbti, ie2idx, sn2idx, ft2idx, jp2idx

base_seed = 2026
seed = base_seed
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

model_path = '/PATH/TO/epoch_10.pth'
lmdb_file = '/PATH/TO/test_vote100_margin85.lmdb'
embed_file = '/PATH/TO/test_qwen_embed_all.pt'
img2idx_file = '/PATH/TO/test_img2idx_map.txt'

batch_size = 256

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

model = build_model('ir_18')
state_dict = torch.load(model_path, map_location='cpu')
model.load_state_dict(state_dict, strict=True)
model = model.to(device)  
model.eval()
print(f"Init weight from {model_path}.")

dataset = MBTI_LMDB_Dataset(lmdb_file, embed_file, img2idx_file, add_aug=False, is_train=False)
eval_loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4, 
                        pin_memory=True, drop_last=False, persistent_workers=False)

person_pred16_probs = defaultdict(list)
person_pred4_probs = defaultdict(list)
person_mbti_label = {}
person_dim4_label = {}
person_img_num = defaultdict(int)

print()
print(model_path.split('/')[-2])


pred16_probs = []
pred4_probs = []
pred16_types = []
pred4_types = []
mbti_label = []
dim4_label = []

with torch.no_grad():
    for batch_idx, (bgr, Ip, Ep, Sp, Np, Fp, Tp, Jp, Pp, 
                    mbti, mbti_percent, vote_num, fr_idx, 
                    embedding) in enumerate(tqdm(eval_loader)):
        bgr = bgr.to(device, non_blocking=True)
        embedding = embedding.to(device, non_blocking=True)
        
        dim4logits, embed, norm = model(bgr)
        dim4probs = F.softmax(dim4logits, dim=-1)

        mbti16_probs = []
        for idx in range(16):
            mbti_type = idx2mbti[idx]
            i0 = ie2idx[mbti_type[0]]
            i1 = sn2idx[mbti_type[1]]
            i2 = ft2idx[mbti_type[2]]
            i3 = jp2idx[mbti_type[3]]

            prob = (
                dim4probs[:, 0, i0] *
                dim4probs[:, 1, i1] *
                dim4probs[:, 2, i2] *
                dim4probs[:, 3, i3]
            )
            mbti16_probs.append(prob)

        mbti16_probs = torch.stack(mbti16_probs, dim=1).to(device)  # (B, 16)
        type16probs = mbti16_probs.detach().cpu().numpy()

        dim4probs = dim4probs.detach().cpu().numpy()

        dim4_true = torch.stack([
            (Ep > Ip).long(),   # 0=I, 1=E
            (Np > Sp).long(),   # 0=S, 1=N
            (Tp > Fp).long(),   # 0=F, 1=T
            (Pp > Jp).long(),   # 0=J, 1=P
        ], dim=1).numpy()

        mbti_label.append(mbti.numpy())
        dim4_label.append(dim4_true)

        pred16_probs.append(type16probs)
        pred4_probs.append(dim4probs)

        mbti_types = np.argmax(type16probs, axis=1)
        dim4_types = np.argmax(dim4probs, axis=-1)
        pred16_types.append(mbti_types)
        pred4_types.append(dim4_types)


        for i in range(fr_idx.size(0)):
            pid = int(fr_idx[i].item())
            person_pred16_probs[pid].append(type16probs[i])
            person_pred4_probs[pid].append(dim4probs[i])
            person_img_num[pid] += 1
            if pid not in person_mbti_label:
                person_mbti_label[pid] = int(mbti[i].item())
            if pid not in person_dim4_label:
                person_dim4_label[pid] = dim4_true[i]

all_person_ids = sorted(person_pred16_probs.keys())
all_mbti_label = []
all_dim4_label = []
all_pred16_probs = []
all_pred4_probs = []

for pid in all_person_ids:
    mean_pred16 = np.stack(person_pred16_probs[pid], axis=0).mean(axis=0)
    mean_pred4 = np.stack(person_pred4_probs[pid], axis=0).mean(axis=0)

    all_pred16_probs.append(mean_pred16)
    all_pred4_probs.append(mean_pred4)
    all_mbti_label.append(person_mbti_label[pid])
    all_dim4_label.append(person_dim4_label[pid])

all_pred16_probs = np.stack(all_pred16_probs, axis=0)
all_pred4_probs = np.stack(all_pred4_probs, axis=0)
all_mbti_label = np.array(all_mbti_label)
all_dim4_label = np.stack(all_dim4_label, axis=0)

all_pred16_types = np.argmax(all_pred16_probs, axis=1)
all_pred4_types = np.argmax(all_pred4_probs, axis=-1)


acc16 = accuracy_score(all_mbti_label, all_pred16_types)
bal_acc16 = balanced_accuracy_score(all_mbti_label, all_pred16_types)
macro_f1_16 = f1_score(all_mbti_label, all_pred16_types, average='macro')
logloss16 = log_loss(all_mbti_label, all_pred16_probs)
top3_acc16 = top_k_accuracy_score(all_mbti_label, all_pred16_probs, k=3)
top5_acc16 = top_k_accuracy_score(all_mbti_label, all_pred16_probs, k=5)
prec16 = precision_score(all_mbti_label, all_pred16_types, average='macro', zero_division=0)
rec16 = recall_score(all_mbti_label, all_pred16_types, average='macro', zero_division=0)
auc16 = roc_auc_score(all_mbti_label, all_pred16_probs, multi_class='ovr', average='macro')

print('16-type Acc:', acc16)
print('16-type Balanced Acc:', bal_acc16)
print('16-type Precision:', prec16)
print('16-type Recall:', rec16)
print('16-type Macro-F1:', macro_f1_16)
print('16-type LogLoss:', logloss16)
print('16-type Top3 Acc:', top3_acc16)
print('16-type Top5 Acc:', top5_acc16)
print('16-type AUC:', auc16)
print()


dim_names = ['IE', 'SN', 'FT', 'JP']
acc4_list = []
bal_acc4_list = []
f1_4_list = []
auc4_list = []
prec4_list = []
rec4_list = []
cm4_dict = {}
report4_dict = {}

for i, name in enumerate(dim_names):
    y_true = all_dim4_label[:, i]
    y_pred = all_pred4_types[:, i]
    y_prob = all_pred4_probs[:, i, 1]

    acc = accuracy_score(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average='binary', zero_division=0)
    auc = roc_auc_score(y_true, y_prob)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(y_true, y_pred, digits=4, zero_division=0)


    acc4_list.append(acc)
    bal_acc4_list.append(bal_acc)
    f1_4_list.append(f1)
    auc4_list.append(auc)
    prec4_list.append(prec)
    rec4_list.append(rec)
    cm4_dict[name] = cm
    report4_dict[name] = report

    print(f'{name} Acc:', acc)
    print(f'{name} Balanced Acc:', bal_acc)
    print(f'{name} Precision:', prec)
    print(f'{name} Recall:', rec)
    print(f'{name} F1:', f1)
    print(f'{name} AUC:', auc)
    print()

print('4-dim Avg Acc:', np.mean(acc4_list))
print('4-dim Avg Balanced Acc:', np.mean(bal_acc4_list))
print('4-dim Avg Precision:', np.mean(prec4_list))
print('4-dim Avg Recall:', np.mean(rec4_list))
print('4-dim Avg F1:', np.mean(f1_4_list))
print('4-dim Avg AUC:', np.mean(auc4_list))
print()

        
all_mbti_label = np.concatenate(mbti_label, axis=0)  # (N)
all_dim4_label = np.concatenate(dim4_label, axis=0)  # (N, 4)
all_pred16_probs = np.concatenate(pred16_probs, axis=0)  # (N, 16)
all_pred4_probs = np.concatenate(pred4_probs, axis=0)  # (N, 4, 2)
all_pred16_types = np.concatenate(pred16_types, axis=0)  # (N)
all_pred4_types = np.concatenate(pred4_types, axis=0)  # (N, 4)

acc16 = accuracy_score(all_mbti_label, all_pred16_types)
bal_acc16 = balanced_accuracy_score(all_mbti_label, all_pred16_types)
macro_f1_16 = f1_score(all_mbti_label, all_pred16_types, average='macro')
logloss16 = log_loss(all_mbti_label, all_pred16_probs)
top3_acc16 = top_k_accuracy_score(all_mbti_label, all_pred16_probs, k=3)
top5_acc16 = top_k_accuracy_score(all_mbti_label, all_pred16_probs, k=5)
prec16 = precision_score(all_mbti_label, all_pred16_types, average='macro', zero_division=0)
rec16 = recall_score(all_mbti_label, all_pred16_types, average='macro', zero_division=0)
auc16 = roc_auc_score(all_mbti_label, all_pred16_probs, multi_class='ovr', average='macro')
cm16 = confusion_matrix(all_mbti_label, all_pred16_types)
report16 = classification_report(all_mbti_label, all_pred16_types, digits=4, zero_division=0)

print('16-type Acc:', acc16)
print('16-type Balanced Acc:', bal_acc16)
print('16-type Precision:', prec16)
print('16-type Recall:', rec16)
print('16-type Macro-F1:', macro_f1_16)
print('16-type LogLoss:', logloss16)
print('16-type Top3 Acc:', top3_acc16)
print('16-type Top5 Acc:', top5_acc16)
print('16-type AUC:', auc16)
print()


dim_names = ['IE', 'SN', 'FT', 'JP']
acc4_list = []
bal_acc4_list = []
f1_4_list = []
auc4_list = []
prec4_list = []
rec4_list = []
cm4_dict = {}
report4_dict = {}

for i, name in enumerate(dim_names):
    y_true = all_dim4_label[:, i]
    y_pred = all_pred4_types[:, i]
    y_prob = all_pred4_probs[:, i, 1]

    acc = accuracy_score(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average='binary', zero_division=0)
    auc = roc_auc_score(y_true, y_prob)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(y_true, y_pred, digits=4, zero_division=0)


    acc4_list.append(acc)
    bal_acc4_list.append(bal_acc)
    f1_4_list.append(f1)
    auc4_list.append(auc)
    prec4_list.append(prec)
    rec4_list.append(rec)
    cm4_dict[name] = cm
    report4_dict[name] = report

    print(f'{name} Acc:', acc)
    print(f'{name} Balanced Acc:', bal_acc)
    print(f'{name} Precision:', prec)
    print(f'{name} Recall:', rec)
    print(f'{name} F1:', f1)
    print(f'{name} AUC:', auc)
    print()

print('4-dim Avg Acc:', np.mean(acc4_list))
print('4-dim Avg Balanced Acc:', np.mean(bal_acc4_list))
print('4-dim Avg Precision:', np.mean(prec4_list))
print('4-dim Avg Recall:', np.mean(rec4_list))
print('4-dim Avg F1:', np.mean(f1_4_list))
print('4-dim Avg AUC:', np.mean(auc4_list))
print()
