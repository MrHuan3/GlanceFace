import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch import distributed as dist
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from dataset import MBTI_Dataset, MBTI_LMDB_Dataset
from net import build_model
from head import build_head
from utils import AverageMeter, compute_accuracy, Logger
import time
import random
import numpy as np
from timm.scheduler.cosine_lr import CosineLRScheduler
import os
import shutil
from losses import vote_entropy_useful_loss
from tqdm import tqdm
from datetime import timedelta


rank = int(os.environ["RANK"])
local_rank = int(os.environ["LOCAL_RANK"])
world_size = int(os.environ["WORLD_SIZE"])

torch.cuda.set_device(local_rank)
device = torch.device("cuda", local_rank)
dist.init_process_group(
    backend="nccl",
    init_method="env://",
    timeout=timedelta(minutes=5),
)


base_seed = 2026
seed = base_seed + rank
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)

def worker_init_fn(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

# cuDNN
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False



output_dir = '/PATH/TO/SAVE/'
exp_name = 'EXP_NAME'  # CHANGE HERE ATTENTION
out_dir = os.path.join(output_dir, exp_name)

if rank == 0:
    os.makedirs(out_dir, exist_ok=True)
    logger = Logger(f'./logs/{exp_name}.log')
    shutil.copy("train_model.py", out_dir)

lmdb_file = '/PATH/TO/train_vote30_margin75.lmdb'
embed_file = '/PATH/TO/train_qwen_embed_all.pt'
img2idx_file = '/PATH/TO/train_img2idx_map.txt'

num_epoch = 10
lr = 0.1
warmup_epoch = 1
min_lr = 2.5e-7
warmup_lr = 2.5e-7
batch_size = 512


augmentation = False

sch_name = 'warmup_cosine'

model = build_model('ir_18')
init_ckpt = './ir18_wf4m_backbone.pth'  # download from AdaFace repo
state_dict = torch.load(init_ckpt, map_location='cpu')
model.load_state_dict(state_dict, strict=False)
print(f"Init weight from {init_ckpt}.")
model = model.to(device)
head = build_head('adaface', 512, 3092, m=0.4, t_alpha=1.0, h=0.333, s=64.0).to(device)



model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank], 
                                                  output_device=local_rank, 
                                                  find_unused_parameters=False)
head = torch.nn.parallel.DistributedDataParallel(head, device_ids=[local_rank], 
                                                 output_device=local_rank, 
                                                 find_unused_parameters=False)


train_para = [{'params': model.parameters()}, {'params': head.parameters()}]
optimizer = optim.SGD(train_para, lr=lr, weight_decay=5e-4, momentum=0.9, nesterov=False)

dataset = MBTI_LMDB_Dataset(lmdb_file, embed_file, img2idx_file, add_aug=True, is_train=True)

sampler_train = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True)
train_loader= DataLoader(
        dataset, sampler=sampler_train,
        batch_size=batch_size,
        num_workers=4,
        pin_memory=True, 
        worker_init_fn=worker_init_fn, 
        prefetch_factor=2, 
        persistent_workers=True
    )
n_iter_per_epoch = len(train_loader)
num_steps = int(num_epoch * n_iter_per_epoch)
warmup_steps = int(warmup_epoch * n_iter_per_epoch)
print(n_iter_per_epoch, num_steps, warmup_steps)

scheduler = CosineLRScheduler(optimizer, t_initial=num_steps, # t_mul=1.,
                lr_min=min_lr, warmup_lr_init=warmup_lr, warmup_t=warmup_steps,
                cycle_limit=1, t_in_epochs=False,
            )


fr_criterion = nn.CrossEntropyLoss()
fr_criterion.to(device)


try:
    for epoch in range(num_epoch):
        sampler_train.set_epoch(epoch)

        batch_time = AverageMeter()
        load_time = AverageMeter()
        top1 = AverageMeter()
        running_loss = AverageMeter()

        end_time = time.time()
        model.train()
        head.train()
        for batch_idx, (bgr, Ip, Ep, Sp, Np, Fp, Tp, Jp, Pp, 
                        mbti, mbti_percent, vote_num, fr_idx, 
                        ie_useful, sn_useful, ft_useful, jp_useful, 
                        embedding) in enumerate(train_loader):
            load_time.update(time.time() - end_time)
            B = bgr.shape[0]

            dim4_true = torch.stack([
                (Ep > Ip).long(),   # 0=I, 1=E
                (Np > Sp).long(),   # 0=S, 1=N
                (Tp > Fp).long(),   # 0=F, 1=T
                (Pp > Jp).long(),   # 0=J, 1=P
            ], dim=1).to(device, non_blocking=True)

            bgr = bgr.to(device, non_blocking=True) # Bx3x112x112
            Ip = Ip.to(device, non_blocking=True)  # (B)
            Ep = Ep.to(device, non_blocking=True)
            Sp = Sp.to(device, non_blocking=True)
            Np = Np.to(device, non_blocking=True)
            Fp = Fp.to(device, non_blocking=True)
            Tp = Tp.to(device, non_blocking=True)
            Jp = Jp.to(device, non_blocking=True)
            Pp = Pp.to(device, non_blocking=True)
            vote_num = vote_num.to(device, non_blocking=True)  # (B)
            fr_idx = fr_idx.to(device, non_blocking=True)  # (B)
            ie_useful = ie_useful.to(device, non_blocking=True).float()
            sn_useful = sn_useful.to(device, non_blocking=True).float()
            ft_useful = ft_useful.to(device, non_blocking=True).float()
            jp_useful = jp_useful.to(device, non_blocking=True).float()
            embedding = embedding.to(device, non_blocking=True)

            ie_target = torch.stack([Ip, Ep], dim=-1).float()
            sn_target = torch.stack([Sp, Np], dim=-1).float()
            ft_target = torch.stack([Fp, Tp], dim=-1).float()
            jp_target = torch.stack([Jp, Pp], dim=-1).float()

            dim4logits, embed, norm = model(bgr, embedding)

            cos_thetas = head(embed, norm, fr_idx)
            fr_loss = fr_criterion(cos_thetas, fr_idx) * 1.0

            ie_loss = vote_entropy_useful_loss(dim4logits[:, 0], ie_target, ie_useful, vote_num, alpha=0.25)
            sn_loss = vote_entropy_useful_loss(dim4logits[:, 1], sn_target, sn_useful, vote_num, alpha=0.25)
            ft_loss = vote_entropy_useful_loss(dim4logits[:, 2], ft_target, ft_useful, vote_num, alpha=0.25)
            jp_loss = vote_entropy_useful_loss(dim4logits[:, 3], jp_target, jp_useful, vote_num, alpha=0.25)

            trait_loss = (ie_loss + sn_loss + ft_loss + jp_loss) * 1.0
            loss = fr_loss + trait_loss

            prec1 = (compute_accuracy(dim4logits[:,0], dim4_true[:,0], topk=(1,))[0] + compute_accuracy(dim4logits[:,1], dim4_true[:,1], topk=(1,))[0] + 
                    compute_accuracy(dim4logits[:,2], dim4_true[:,2], topk=(1,))[0] + compute_accuracy(dim4logits[:,3], dim4_true[:,3], topk=(1,))[0]) / 4

            top1.update(prec1.item())
            optimizer.zero_grad()

            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)  # grad clip
            optimizer.step()

            scheduler.step_update(epoch * n_iter_per_epoch + batch_idx)
            running_loss.update(loss.item())

            batch_time.update(time.time() - end_time)
            end_time = time.time()
            lr_now = optimizer.param_groups[0]['lr']

            if batch_idx % 10 == 0:
                if local_rank == 0:
                    print('Loss:', loss.item(), "Perc:", prec1.item())
                    logger("Epoch-Iter [%d/%d][%d/%d] Time_tot/load [%f][%f] lr [%g] loss [%f] Top1 [%f]"%(
                        epoch + 1, num_epoch , batch_idx, len(train_loader), batch_time.avg,
                        load_time.avg, lr_now, running_loss.avg,top1.avg))
        
        if local_rank == 0:
            torch.save(model.module.state_dict(), os.path.join(out_dir, f"epoch_{epoch+1}.pth"))
            print('save model')

finally:
    if dist.is_initialized():
        dist.destroy_process_group()


