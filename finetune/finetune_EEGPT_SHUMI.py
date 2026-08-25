import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

# EEGPT dependencies live in finetune/EEGPT/Modules
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "EEGPT"))

from Modules.models.EEGPT_mcae_finetune import EEGPTClassifier


"""
维度说明:
==========
1. EEGPT预训练模型Encoder输入维度:
   - img_size = [58, 1024]  # [channels, time_points]
   - patch_size = 64
   - patch_stride = 64
   - 时间token数量 = (1024 - 64) / 64 + 1 = 16
   - 通道token数量 = 58
   - 总token数量 = 58 × 16 = 928 (不包括CLS token)

2. SHU-MI预处理后数据维度:
   - Shape: (batch_size, 32, 800)
   - 通道数: 32
   - 时间点数: 800 (4秒 × 200 Hz)

3. 维度匹配策略:
   - 通道数: 32 (SHU-MI) vs 58 (预训练) - 可以不一致，通过chan_conv映射
   - 时间token维度: 必须保持一致 (16个)
   - 方法: 使用temporal_interpolation将800插值到1024
   - 结果: (1024 - 64) / 64 + 1 = 16个时间token ✓
"""

DATA_CHANNELS = [
    "FP1", "FP2", "FZ", "F3", "F4", "F7", "F8",
    "FC1", "FC2", "FC5", "FC6",
    "CZ", "C3", "C4", "T3", "T4",
    "A1", "A2",
    "CP1", "CP2", "CP5", "CP6",
    "PZ", "P3", "P4",
    "T5", "T6",
    "PO3", "PO4",
    "OZ", "O1", "O2",
]

MODEL_NAME_MAP = {
    "FP1": "FP1",
    "FP2": "FP2",
    "FZ": "FZ",
    "F3": "F3",
    "F4": "F4",
    "F7": "F7",
    "F8": "F8",
    "FC1": "FC1",
    "FC2": "FC2",
    "FC5": "FC5",
    "FC6": "FC6",
    "CZ": "CZ",
    "C3": "C3",
    "C4": "C4",
    "T3": "T7",
    "T4": "T8",
    "A1": "TP7",
    "A2": "TP8",
    "CP1": "CP1",
    "CP2": "CP2",
    "CP5": "CP5",
    "CP6": "CP6",
    "PZ": "PZ",
    "P3": "P3",
    "P4": "P4",
    "T5": "P7",
    "T6": "P8",
    "PO3": "PO3",
    "PO4": "PO4",
    "OZ": "OZ",
    "O1": "O1",
    "O2": "O2",
}

CHANNELS = [MODEL_NAME_MAP[name] for name in DATA_CHANNELS]

# SHU-MI数据维度: (batch, 32, 800)
# 预训练模型期望: img_size=[58, 1024], patch_size=64, patch_stride=64
# 时间token数量 = (1024 - 64) / 64 + 1 = 16
# 为了保持时间token数量一致，使用temporal_interpolation将800插值到1024
TRIAL_SAMPLES = 200 * 4  # 原始数据: 4 seconds @ 200 Hz = 800
DESIRED_TIME_LEN = 1024  # 目标时间长度，匹配预训练模型的token维度


def min_max_normalize(x: torch.Tensor, low=-1, high=1):
    """Normalize tensor to [low, high] range per trial."""
    if len(x.shape) == 2:  # (channels, time)
        xmin = x.min()
        xmax = x.max()
        if xmax - xmin == 0:
            return torch.zeros_like(x)
        x_norm = (x - xmin) / (xmax - xmin)
        x_norm -= 0.5
        x_norm += (high + low) / 2
        return (high - low) * x_norm
    elif len(x.shape) == 3:  # (batch, channels, time)
        xmin = torch.min(torch.min(x, keepdim=True, dim=1)[0], keepdim=True, dim=-1)[0]
        xmax = torch.max(torch.max(x, keepdim=True, dim=1)[0], keepdim=True, dim=-1)[0]
        constant_trials = (xmax - xmin) == 0
        if torch.any(constant_trials):
            xmax[constant_trials] = xmax[constant_trials] + 1e-6
        x_norm = (x - xmin) / (xmax - xmin)
        x_norm -= 0.5
        x_norm += (high + low) / 2
        return (high - low) * x_norm
    else:
        raise ValueError(f"Unexpected tensor shape: {x.shape}")


class SHUMIDataset(Dataset):
    def __init__(self, tensor_path: Path, augment: bool = False):
        data = torch.load(tensor_path)
        x = data["x"].float()
        # Normalize data per trial (each trial is 2D: channels x time)
        x_normalized = []
        for i in range(x.shape[0]):
            trial = x[i]  # Shape: (channels, time)
            normalized = min_max_normalize(trial, low=-1, high=1)
            x_normalized.append(normalized)
        self.x = torch.stack(x_normalized)
        self.y = data["y"].long()
        self.augment = augment

    def __len__(self):
        return self.x.shape[0]

    def __getitem__(self, idx):
        x = self.x[idx]
        if self.augment:
            x = x + 0.01 * torch.randn_like(x)
        return x, self.y[idx]


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_model(checkpoint_path: Path, device: torch.device, use_fp16: bool):
    """
    构建EEGPT分类模型
    
    维度说明:
    - 输入数据: (batch, 32, 800) - SHU-MI预处理后的数据
    - 通道数: 32 (SHU-MI) vs 58 (预训练模型) - 可以不一致
    - 时间维度: 800 -> 通过temporal_interpolation插值到1024
    - 时间token数量: 16 (保持一致)
      - 预训练: (1024 - 64) / 64 + 1 = 16
      - SHU-MI: (1024 - 64) / 64 + 1 = 16 (插值后)
    """
    model = EEGPTClassifier(
        num_classes=2,
        in_channels=len(CHANNELS),  # 32 channels from SHU-MI
        img_size=[len(CHANNELS), DESIRED_TIME_LEN],  # [32, 1024] - 通道数可以不一致，但时间token维度保持一致
        desired_time_len=DESIRED_TIME_LEN,  # 1024 - 通过temporal_interpolation从800插值到1024
        use_channels_names=CHANNELS,
        use_chan_conv=True,  # 将32通道映射到模型期望的通道数
        use_predictor=True,
        use_avg=True,
        use_freeze_encoder=True,  # Freeze encoder to stabilize training
        patch_stride=64,  # 保持与预训练模型一致
    )
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    state_dict = ckpt.get("state_dict", ckpt)
    
    # Map encoder.xxx to target_encoder.xxx for loading pretrained weights
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith("encoder."):
            new_key = "target_encoder." + k[8:]  # Remove "encoder." prefix and add "target_encoder."
            new_state_dict[new_key] = v
        elif k.startswith("target_encoder."):
            new_state_dict[k] = v
        # Skip other keys that don't match (like predictor, reconstructor, etc.)
    
    missing, unexpected = model.load_state_dict(new_state_dict, strict=False)
    if missing:
        print(f"[Info] Missing keys ({len(missing)}): {missing[:5]} ...")
    if unexpected:
        print(f"[Info] Unexpected keys ({len(unexpected)}): {unexpected[:5]} ...")
    model.to(device)
    # Only convert to half precision if explicitly requested
    if use_fp16 and device.type == "cuda":
        model = model.half()
    else:
        # Ensure model is in float32
        model = model.float()
    return model


def evaluate(model, loader, device, criterion, use_fp16: bool):
    model.eval()
    all_logits = []
    all_labels = []
    losses = []

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True).float()  # Ensure float32
            y = y.to(device, non_blocking=True)
            # Don't convert to half precision for now
            # if use_fp16 and device.type == "cuda":
            #     x = x.half()
            logits = model(x)
            loss = criterion(logits, y)
            losses.append(loss.item() * x.size(0))
            all_logits.append(logits.cpu())
            all_labels.append(y.cpu())

    logits = torch.cat(all_logits).float()
    labels = torch.cat(all_labels)
    probs = torch.softmax(logits, dim=1)[:, 1].numpy()
    preds = logits.argmax(dim=1).numpy()
    labels_np = labels.numpy()

    metrics = {}
    metrics["loss"] = float(np.sum(losses) / len(labels_np))
    metrics["balanced_accuracy"] = float(balanced_accuracy_score(labels_np, preds))
    try:
        metrics["auc_pr"] = float(average_precision_score(labels_np, probs))
    except ValueError:
        metrics["auc_pr"] = float("nan")
    try:
        metrics["auroc"] = float(roc_auc_score(labels_np, probs))
    except ValueError:
        metrics["auroc"] = float("nan")
    return metrics


def run_one_seed(args, seed):
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_dataset = SHUMIDataset(args.data_root / "train.pt", augment=True)
    val_dataset = SHUMIDataset(args.data_root / "val.pt", augment=False)
    test_dataset = SHUMIDataset(args.data_root / "test.pt", augment=False)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    # Disable FP16 for stability
    use_fp16 = False
    model = build_model(args.checkpoint, device, use_fp16)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_state = None
    best_metric = -np.inf
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for batch_idx, (x, y) in enumerate(train_loader):
            x = x.to(device, non_blocking=True).float()  # Ensure float32
            y = y.to(device, non_blocking=True)
            
            logits = model(x)
            loss = criterion(logits, y)
            
            if torch.isnan(loss) or torch.isinf(loss):
                print(f"[Error] NaN/Inf loss detected at epoch {epoch}, batch {batch_idx}, skipping")
                continue
            
            optimizer.zero_grad()
            loss.backward()
            
            if args.grad_clip > 0:
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                if torch.isnan(grad_norm) or torch.isinf(grad_norm):
                    print(f"[Error] NaN/Inf gradient norm detected, skipping update")
                    continue
            
            optimizer.step()
            
            running_loss += loss.item()
        scheduler.step()

        val_metrics = evaluate(model, val_loader, device, criterion, use_fp16)
        history.append(
            {
                "epoch": epoch,
                "train_loss": running_loss / len(train_loader),
                **{f"val_{k}": v for k, v in val_metrics.items()},
            }
        )
        print(
            f"[Seed {seed}] Epoch {epoch}/{args.epochs} "
            f"TrainLoss={running_loss/len(train_loader):.4f} "
            f"ValBalancedAcc={val_metrics['balanced_accuracy']:.4f}"
        )

        if val_metrics["balanced_accuracy"] > best_metric:
            best_metric = val_metrics["balanced_accuracy"]
            best_state = {k: v.float().cpu() for k, v in model.state_dict().items()}

    if best_state is None:
        best_state = {k: v.float().cpu() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)

    val_metrics = evaluate(model, val_loader, device, criterion, use_fp16)
    test_metrics = evaluate(model, test_loader, device, criterion, use_fp16)

    return {
        "seed": seed,
        "val": val_metrics,
        "test": test_metrics,
        "history": history,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune EEGPT on SHU-MI dataset.")
    parser.add_argument(
        "--data_root",
        type=Path,
        default=Path("datasets/downstream/SHU-MI/processed"),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoint/eegpt_mcae_58chs_4s_large4E.ckpt"),
    )
    parser.add_argument("--output_dir", type=Path, default=Path("experiments/shu_mi"))
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--grad_clip", type=float, default=0.5)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--no_fp16", action="store_true", help="Disable FP16 on CUDA devices.")
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[7, 17, 27],
        help="Random seeds for repeated runs.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    all_results = []
    for seed in args.seeds:
        result = run_one_seed(args, seed)
        all_results.append(result)
        out_path = args.output_dir / f"metrics_seed{seed}.json"
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2)
        print(f"[Info] Saved metrics for seed {seed} to {out_path}")

    tests = [res["test"] for res in all_results]
    summary = {}
    for metric in ["balanced_accuracy", "auc_pr", "auroc"]:
        values = [t[metric] for t in tests]
        summary[metric] = {
            "mean": float(np.nanmean(values)),
            "std": float(np.nanstd(values)),
            "values": values,
        }

    summary_path = args.output_dir / "summary.json"
    with open(summary_path, "w") as f:
        json.dump(
            {
                "seeds": args.seeds,
                "test_summary": summary,
                "all_results": all_results,
            },
            f,
            indent=2,
        )
    print(f"[Done] Summary written to {summary_path}")


if __name__ == "__main__":
    main()

