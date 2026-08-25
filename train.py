import torch
import torchvision
from torch.utils.data import Dataset, DataLoader
import numpy as np
from collections import OrderedDict
from PIL import Image
from copy import deepcopy
from glob import glob
from time import time
import argparse
import logging
import os
import random
from accelerate import Accelerator
from torch.nn.utils import clip_grad_norm_
from torch.optim.lr_scheduler import OneCycleLR

os.environ["CUDA_VISIBLE_DEVICES"] = "4,5,6,7"
# os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"

from model import EEG_DiT_models, PCAEmbedder
# , PatchEmbedder
from diffusion import create_diffusion
# from diffusers.models import AutoencoderKL
from Dataset import create_SEEDV_Dataset, create_SEED_Dataset, create_TUAB_Dataset
from TUEG_dataset import PretrainingDataset
from Augmentation import random_augmentation


#################################################################################
#                             Training Helper Functions                         #
#################################################################################
# 用指数滑动平均（EMA）跟踪模型参数，使模型更加稳定。
@torch.no_grad()
def update_ema(ema_model, model, decay=0.9999):
    """
    Step the EMA model towards the current model.
    """
    ema_params = OrderedDict(ema_model.named_parameters())
    model_params = OrderedDict(model.named_parameters())

    for name, param in model_params.items():
        name = name.replace("module.", "")
        # TODO: Consider applying only to params that require_grad to avoid small numerical changes of pos_embed
        ema_params[name].mul_(decay).add_(param.data, alpha=1 - decay)
# 关闭 EMA 模型梯度，避免更新
def requires_grad(model, flag=True):
    """
    Set requires_grad flag for all parameters in a model.
    """
    for p in model.parameters():
        p.requires_grad = flag

def create_logger(logging_dir):
    """
    Create a logger that writes to a log file and stdout.
    """
    logging.basicConfig(
        level=logging.INFO,
        format='[\033[34m%(asctime)s\033[0m] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        handlers=[logging.StreamHandler(), logging.FileHandler(f"{logging_dir}/log.txt")]
    )
    logger = logging.getLogger(__name__)
    return logger

def center_crop_arr(pil_image, image_size):
    """
    Center cropping implementation from ADM.
    https://github.com/openai/guided-diffusion/blob/8fb3ad9197f16bbc40620447b2742e13458d2831/guided_diffusion/image_datasets.py#L126
    """
    while min(*pil_image.size) >= 2 * image_size:
        pil_image = pil_image.resize(
            tuple(x // 2 for x in pil_image.size), resample=Image.BOX
        )

    scale = image_size / min(*pil_image.size)
    pil_image = pil_image.resize(
        tuple(round(x * scale) for x in pil_image.size), resample=Image.BICUBIC
    )

    arr = np.array(pil_image)
    crop_y = (arr.shape[0] - image_size) // 2
    crop_x = (arr.shape[1] - image_size) // 2
    return Image.fromarray(arr[crop_y: crop_y + image_size, crop_x: crop_x + image_size])

# 设置随机种子
def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
# 从 EEG 信号中随机取一个窗口
def load_fn(x):
    x = torch.load(x)
    
    window_length = 4*200  # 取 4 秒信号（每秒 256Hz）
    data_length = x.shape[1]  

    # Calculate the maximum starting index for the windows
    max_start_index = data_length - window_length

    # Generate random indices
    if max_start_index>0:
        index = random.randint(0, max_start_index - 1)
        x = x[:, index:index + window_length]
    x = x.to(torch.float)

    # 归一化处理
    mean = x.mean(dim=1, keepdim=True)
    std = x.std(dim=1, keepdim=True)
    x = (x - mean) / std

    return x

# def load_merged_dataset():
#     train_dataset = torchvision.datasets.DatasetFolder(root="./pretrains/merged/TrainFolder/", loader=load_fn,  extensions=['.edf'])
#     valid_dataset = torchvision.datasets.DatasetFolder(root="./pretrains/merged/ValidFolder/", loader=load_fn, extensions=['.edf'])

#     return train_dataset, valid_dataset
def load_merged_dataset():
    full_dataset = PretrainingDataset('/data3/liyh/mdb') 
    n = len(full_dataset)
    train_size = int(0.95 * n)
    val_size = n - train_size
    train_dataset, valid_dataset = torch.utils.data.random_split(full_dataset, [train_size, val_size])
    return train_dataset, valid_dataset

#################################################################################
#                                  Training Loop                                #
#################################################################################
class PatchEmbedder(torch.nn.Module):
    def __init__(self, patch_size=200):
        super().__init__()
        self.patch_size = patch_size

    def split(self, x):
        """
        将EEG信号切成patch
        x: (B, C, T)
        return: (B, C*S, patch_size)  —— 每个patch作为一个token
        """
        B, C, T = x.shape
        assert T % self.patch_size == 0, f"T={T}不能被patch_size={self.patch_size}整除"
        S = T // self.patch_size
        # (B, C, S, patch_size) -> (B, C*S, patch_size)
        return x.view(B, C, S, self.patch_size).reshape(B, C*S, self.patch_size)
def main(args):
    set_seed(42)
    assert torch.cuda.is_available(), "Training currently requires at least one GPU."

    # Setup accelerator:
    # accelerator = Accelerator(mixed_precision='fp16')
    accelerator = Accelerator()
    device = accelerator.device
    print(f"Device: {device}")

    train_data, val_data = load_merged_dataset()

    # Create DataLoaders for each set
    train_loader = DataLoader(train_data, batch_size=32, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_data, batch_size=32, shuffle=False, num_workers=4)
    print(f"Train data: {len(train_loader)} steps, Val data: {len(val_loader)} steps")

    # Setup an experiment folder:
    if accelerator.is_main_process:
        os.makedirs(args.results_dir, exist_ok=True)  # Make results folder (holds all experiment subfolders)
        experiment_index = len(glob(f"{args.results_dir}/*"))
        model_string_name = 'EEG_DiT'
        experiment_dir = f"{args.results_dir}/{experiment_index:03d}-{model_string_name}"  # Create an experiment folder
        checkpoint_dir = f"{experiment_dir}/checkpoints"  # Stores saved model checkpoints
        os.makedirs(checkpoint_dir, exist_ok=True)
        logger = create_logger(experiment_dir)
        logger.info(f"Experiment directory created at {experiment_dir}")
    else:
        logger = logging.getLogger(__name__)  # 在非主进程中创建一个简单的 logger

    model = EEG_DiT_models['EEG_DiT_large'](input_size=6000, in_channels=19, segment_size=200, Encoder_type='EEG_ViT_large')
    start_epoch = 0
    start_step = 0

    # if args.ckpt is not None:
    #     ckpt_path = args.ckpt
    #     checkpoint = torch.load(ckpt_path, map_location=device)
    #     model.load_state_dict(checkpoint["model"])
    #     ema.load_state_dict(checkpoint["ema"])
    #     opt.load_state_dict(checkpoint["opt"])
    #     if "scheduler" in checkpoint:
    #         scheduler.load_state_dict(checkpoint["scheduler"])
    #     start_epoch = checkpoint.get("epoch", 0)
    #     start_step = checkpoint.get("step", 0)
    #     print(f"Resumed from checkpoint {ckpt_path} (epoch={start_epoch}, step={start_step})")
    model = model.to(device)

    ema = deepcopy(model).to(device)
    requires_grad(ema, flag=False)
    diffusion = create_diffusion(timestep_respacing='')

    if accelerator.is_main_process:
        logger.info(f"EEG-DiT Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.05, betas=(0.9, 0.999))
    scheduler = OneCycleLR(opt, max_lr=5e-4, epochs=args.epochs, steps_per_epoch=len(train_loader), pct_start=0.2)
    
    # Prepare models for training:
    model, opt, scheduler, train_loader, val_loader = accelerator.prepare(model, opt, scheduler, train_loader, val_loader)

    update_ema(ema, model, decay=0)  # Ensure EMA is initialized with synced weights
    model.train()  # important! This enables embedding dropout for classifier-free guidance
    ema.eval()  # EMA model should always be in eval mode

    train_steps = 0
    log_steps = 0
    running_loss = 0
    start_time = time()

    if accelerator.is_main_process:
        logger.info(f"Training for {args.epochs} epochs...")
    for epoch in range(args.epochs):
        if accelerator.is_main_process:
            logger.info(f"Beginning epoch {epoch}...")
        
        for step, item in enumerate(train_loader):
            x = item.to(device)
            # 仅使用原信号作为条件输入
            y = x.clone().detach().to(device)
            # 使用原信号+增强信号作为条件输入
            y1, y2 = random_augmentation(x)
            y1, y2 = y1.to(device), y2.to(device)
            # 原信号以及两个增强版本（实际上 y1 和 y2 的增强过程是一样的）
            y_comb = torch.cat((y, y1, y2), dim=1).to(device)  # (N, 58*3, T)
            # 时间步采样
            t = torch.randint(0, diffusion.num_timesteps, (x.shape[0],), device=device)
            # 使用PCA
            PCAEncoder = PCAEmbedder(segment_size=200, num_components=10, hidden_size=512)
            # # 不用PCA
            # PatchEncoder = PatchEmbedder(patch_size=200)
            x = PCAEncoder.batch_pca_encoder(x)[0].to(device)
            # x = PatchEncoder.split(x).to(device)

            # model_kwargs = dict(y=y)
            model_kwargs = dict(y=y_comb)
            # 对输入样本 x 在时间步 t 上随机加噪音，model _kwargs 是条件输入
            loss_dict = diffusion.training_losses(model, x, t, model_kwargs)
            loss = loss_dict["loss"].mean()

            accelerator.backward(loss)
            clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            scheduler.step()
            opt.zero_grad()
            update_ema(ema, model)

            # Log loss values:
            running_loss += loss.item()
            log_steps += 1
            train_steps += 1
            if train_steps % args.log_every == 0:
                # Measure training speed:
                torch.cuda.synchronize()
                end_time = time()
                steps_per_sec = log_steps / (end_time - start_time)
                # Reduce loss history over all processes:
                avg_loss = torch.tensor(running_loss / log_steps, device=device)
                avg_loss = accelerator.gather(avg_loss).mean().item()  # 汇总所有 GPU 的损失值
                if accelerator.is_main_process:
                    logger.info(f"(step={train_steps:07d}) Train Loss: {avg_loss:.4f}, Train Steps/Sec: {steps_per_sec:.2f}")
                # Reset monitoring variables:
                running_loss = 0
                log_steps = 0
                start_time = time()
            
            # Save EEG_DiT checkpoint:
            if train_steps % args.ckpt_every == 0 and train_steps > 0:
                if accelerator.is_main_process:
                    checkpoint = {
                        "model": model.module.state_dict() if hasattr(model, 'module') else model.state_dict(),
                        "ema": ema.state_dict(),
                        "opt": opt.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "epoch": epoch,
                        "step": train_steps,
                        "args": args
                    }
                    checkpoint_path = f"{checkpoint_dir}/{train_steps:07d}.pt"
                    torch.save(checkpoint, checkpoint_path)
                    logger.info(f"Saved checkpoint to {checkpoint_path}")

        # validation
        model.eval()
        total_loss = 0
        with torch.no_grad():
            for step, item in enumerate(val_loader):
                x = item.to(device)
                # 仅使用原信号作为条件输入
                y = x.clone().detach().to(device)
                # 使用原信号+增强信号作为条件输入
                y1, y2 = random_augmentation(x)
                y1, y2 = y1.to(device), y2.to(device)
                y_comb = torch.cat((y, y1, y2), dim=1).to(device)  # (N, 58*3, T)
                t = torch.randint(0, diffusion.num_timesteps, (x.shape[0],), device=device)

                x = PCAEncoder.batch_pca_encoder(x)[0].to(device)
                # x = PatchEncoder.split(x).to(device)

                # model_kwargs = dict(y=y)
                model_kwargs = dict(y=y_comb)
                loss_dict = diffusion.training_losses(model, x, t, model_kwargs)
                loss = loss_dict["loss"].mean()
                total_loss += loss.item()
        
        avg_loss = total_loss / len(val_loader)
        logger.info(f"Epoch {epoch} Validation Loss: {avg_loss:.4f}")
        torch.cuda.empty_cache()

    model.eval()

    if accelerator.is_main_process:
        logger.info("Training complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=str, default="/data3/liyh/pretrain_pca10_results", help="Directory to save results.")
    parser.add_argument("--epochs", type=int, default=40, help="Number of epochs to train.")
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--ckpt-every", type=int, default=5000)
    parser.add_argument("--ckpt", type=str, default=None)
    # parser.add_argument('--ckpt', type=str, default='pretrain_results/Large_PCA_with_AUG/checkpoints/0040000.pt')
    args = parser.parse_args()
    main(args)