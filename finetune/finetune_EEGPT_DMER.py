"""
在DMER数据集上finetune EEGPT模型

任务：混合表情分布预测
- 61个被试者
- 18个通道
- 300Hz采样率
- 4秒样本长度
- 10个类别的分布标签

评估指标：
- Chebyshev(↓)
- Clark(↓)
- Canberra(↓)
- KL(↓)
- Cosine(↑)
- Intersection(↑)

输出平均值和标准差（mean ± std）
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial import distance
from torch.utils.data import DataLoader, Dataset

# EEGPT dependencies live in finetune/EEGPT/Modules
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "EEGPT"))

from Modules.models.EEGPT_mcae_finetune import EEGPTClassifier


# DMER数据配置
DMER_CHANNELS = 18  # 18个通道
EEG_SAMPLING_RATE = 300  # Hz
SEGMENT_DURATION_SEC = 4  # 秒
SAMPLES_PER_SEGMENT = EEG_SAMPLING_RATE * SEGMENT_DURATION_SEC  # 1200
NUM_CLASSES = 10  # 10个表情类别

# 预训练模型配置
# 预训练模型期望: img_size=[58, 1024], patch_size=64, patch_stride=64
# 时间token数量 = (1024 - 64) / 64 + 1 = 16
# 为了保持时间token数量一致，使用temporal_interpolation将1200插值到1024
DESIRED_TIME_LEN = 1024  # 目标时间长度，匹配预训练模型的token维度

# 预训练模型的58通道名称
PRETRAINED_CHANNELS = [
    'FP1', 'FPZ', 'FP2',
    'AF7', 'AF3', 'AF4', 'AF8',
    'F7', 'F5', 'F3', 'F1', 'FZ', 'F2', 'F4', 'F6', 'F8',
    'FT7', 'FC5', 'FC3', 'FC1', 'FCZ', 'FC2', 'FC4', 'FC6', 'FT8',
    'T7', 'C5', 'C3', 'C1', 'CZ', 'C2', 'C4', 'C6', 'T8',
    'TP7', 'CP5', 'CP3', 'CP1', 'CPZ', 'CP2', 'CP4', 'CP6', 'TP8',
    'P7', 'P5', 'P3', 'P1', 'PZ', 'P2', 'P4', 'P6', 'P8',
    'PO7', 'PO5', 'PO3', 'POZ', 'PO4', 'PO6', 'PO8',
    'O1', 'OZ', 'O2',
]


class DMERDataset(Dataset):
    """DMER数据集类"""

    def __init__(self, eeg_data, labels, augment=False):
        """
        Args:
            eeg_data: EEG数据，shape (N, 18, 1200) 或 (18, 4, N, 300)
            labels: 标签分布，shape (N, 10)
            augment: 是否使用数据增强
        """
        # 处理数据维度
        if len(eeg_data.shape) == 4:
            # (18, 4, N, 300) -> (N, 18, 1200)
            eeg_data = eeg_data.transpose(2, 0, 1, 3)  # (N, 18, 4, 300)
            eeg_data = eeg_data.reshape(eeg_data.shape[0], eeg_data.shape[1], -1)  # (N, 18, 1200)
        
        self.eeg_data = torch.tensor(eeg_data).float() if isinstance(eeg_data, np.ndarray) else eeg_data.float()
        self.labels = torch.tensor(labels).float() if isinstance(labels, np.ndarray) else labels.float()
        self.augment = augment
        
        # 检查并清理数据中的异常值
        if isinstance(self.eeg_data, torch.Tensor):
            # 将NaN和Inf替换为0
            self.eeg_data = torch.where(torch.isnan(self.eeg_data) | torch.isinf(self.eeg_data), 
                                      torch.zeros_like(self.eeg_data), self.eeg_data)
            # 裁剪极端值到合理范围
            self.eeg_data = torch.clamp(self.eeg_data, -100.0, 100.0)
        
        # 确保标签是有效的分布（和为1）
        if isinstance(self.labels, torch.Tensor):
            # 归一化标签，确保和为1
            label_sums = self.labels.sum(dim=1, keepdim=True)
            label_sums = torch.where(label_sums == 0, torch.ones_like(label_sums), label_sums)
            self.labels = self.labels / label_sums

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        x = self.eeg_data[idx].clone()
        
        # 数据增强：添加小的随机噪声
        if self.augment:
            noise = 0.01 * torch.randn_like(x)
            x = x + noise
            # 确保增强后的数据也在合理范围内
            x = torch.clamp(x, -100.0, 100.0)
        
        return x, self.labels[idx]


def set_seed(seed: int):
    """设置随机种子"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_model(checkpoint_path: Path, device: torch.device, num_classes=10):
    """
    构建EEGPT分布预测模型
    
    DMER数据维度: (batch, 18, 1200)
    预训练模型期望: img_size=[58, 1024], patch_size=64, patch_stride=64
    时间token数量: 16 (保持一致)
    """
    model = EEGPTClassifier(
        num_classes=num_classes,
        in_channels=DMER_CHANNELS,  # 18 channels from DMER
        img_size=[len(PRETRAINED_CHANNELS), DESIRED_TIME_LEN],  # [58, 1024]
        desired_time_len=DESIRED_TIME_LEN,  # 1024 - 通过temporal_interpolation从1200插值到1024
        use_channels_names=PRETRAINED_CHANNELS,
        use_chan_conv=True,  # 将18通道映射到模型期望的通道数
        use_predictor=True,
        use_avg=True,
        use_freeze_encoder=True,  # Freeze encoder to stabilize training
        patch_stride=64,  # 保持与预训练模型一致
    )
    
    # 加载预训练权重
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
    model = model.float()
    
    return model


def compute_distribution_metrics(pred_dist, true_dist):
    """
    计算分布预测的评估指标
    
    Args:
        pred_dist: 预测分布，shape (N, 10)
        true_dist: 真实分布，shape (N, 10)
    
    Returns:
        dict: 包含各种指标的字典
    """
    # 确保是numpy数组
    if isinstance(pred_dist, torch.Tensor):
        pred_dist = pred_dist.detach().cpu().numpy()
    if isinstance(true_dist, torch.Tensor):
        true_dist = true_dist.detach().cpu().numpy()
    
    # 确保是有效的分布（和为1，非负）
    pred_dist = np.clip(pred_dist, 0, None)
    pred_dist = pred_dist / (pred_dist.sum(axis=1, keepdims=True) + 1e-10)
    
    true_dist = np.clip(true_dist, 0, None)
    true_dist = true_dist / (true_dist.sum(axis=1, keepdims=True) + 1e-10)
    
    metrics = {}
    
    # 计算每个样本的指标，然后取平均
    chebyshev_dists = []
    clark_dists = []
    canberra_dists = []
    kl_dists = []
    cosine_sims = []
    intersections = []
    
    for i in range(len(pred_dist)):
        pred = pred_dist[i]
        true = true_dist[i]
        
        # Chebyshev距离 (L∞)
        chebyshev = np.max(np.abs(pred - true))
        chebyshev_dists.append(chebyshev)
        
        # Clark距离
        clark = np.sqrt(np.sum(((pred - true) ** 2) / (pred + true + 1e-10)))
        clark_dists.append(clark)
        
        # Canberra距离
        canberra = np.sum(np.abs(pred - true) / (np.abs(pred) + np.abs(true) + 1e-10))
        canberra_dists.append(canberra)
        
        # KL散度
        kl = np.sum(true * np.log((true + 1e-10) / (pred + 1e-10)))
        kl_dists.append(kl)
        
        # Cosine相似度
        cosine = 1 - distance.cosine(pred, true)
        cosine_sims.append(cosine)
        
        # Intersection (重叠度)
        intersection = np.sum(np.minimum(pred, true))
        intersections.append(intersection)
    
    metrics['chebyshev'] = float(np.mean(chebyshev_dists))
    metrics['clark'] = float(np.mean(clark_dists))
    metrics['canberra'] = float(np.mean(canberra_dists))
    metrics['kl'] = float(np.mean(kl_dists))
    metrics['cosine'] = float(np.mean(cosine_sims))
    metrics['intersection'] = float(np.mean(intersections))
    
    return metrics


def evaluate(model, loader, device, criterion):
    """评估模型"""
    model.eval()
    all_logits = []
    all_labels = []
    valid_losses = []
    total_valid_samples = 0

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True).float()
            y = y.to(device, non_blocking=True)
            
            logits = model(x)
            
            # 检查logits是否包含NaN/Inf
            if torch.isnan(logits).any() or torch.isinf(logits).any():
                # 将NaN/Inf替换为0
                logits = torch.where(torch.isnan(logits) | torch.isinf(logits), 
                                    torch.zeros_like(logits), logits)
            
            # 计算KL散度损失（需要log_softmax）
            log_probs = F.log_softmax(logits, dim=1)
            loss = criterion(log_probs, y)
            
            # 只累计有效的loss值
            if not (torch.isnan(loss) or torch.isinf(loss)):
                valid_losses.append(loss.item() * x.size(0))
                total_valid_samples += x.size(0)
            
            all_logits.append(logits.cpu())
            all_labels.append(y.cpu())

    logits = torch.cat(all_logits).float()
    labels = torch.cat(all_labels)
    
    # 再次清理logits中的NaN/Inf
    logits = torch.where(torch.isnan(logits) | torch.isinf(logits), 
                        torch.zeros_like(logits), logits)
    
    # 转换为分布（softmax）
    pred_dist = F.softmax(logits, dim=1)
    
    # 计算分布指标
    metrics = compute_distribution_metrics(pred_dist, labels)
    
    # 计算平均loss
    if len(valid_losses) > 0:
        metrics["loss"] = float(np.sum(valid_losses) / total_valid_samples)
    else:
        metrics["loss"] = 0.0
    
    return metrics


def run_one_seed(args, seed):
    """运行一个随机种子的训练和评估"""
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Seed {seed}] Using device: {device}")
    
    # 加载数据
    print(f"[Seed {seed}] Loading data from {args.data_root}...")
    
    # 获取所有存在的被试者ID
    eeg_files = sorted(args.data_root.glob("eeg_data_augment_*.npy"))
    subject_ids = []
    for eeg_file in eeg_files:
        subject_id = int(eeg_file.stem.split("_")[-1])
        label_file = args.data_root / f"label_augment_{subject_id}.npy"
        if label_file.exists():
            subject_ids.append(subject_id)
    
    subject_ids = sorted(subject_ids)
    print(f"[Seed {seed}] Found {len(subject_ids)} subjects: {subject_ids[:5]}...{subject_ids[-5:]}")
    
    # 划分训练集、验证集和测试集（按被试者划分，避免数据泄露）
    # 使用前80%作为训练集，10%作为验证集，10%作为测试集
    n_subjects = len(subject_ids)
    n_train_subjects = int(n_subjects * 0.8)
    n_val_subjects = int(n_subjects * 0.1)
    n_test_subjects = n_subjects - n_train_subjects - n_val_subjects
    
    train_subject_ids = subject_ids[:n_train_subjects]
    val_subject_ids = subject_ids[n_train_subjects:n_train_subjects + n_val_subjects]
    test_subject_ids = subject_ids[n_train_subjects + n_val_subjects:]
    
    print(f"[Seed {seed}] Train subjects: {len(train_subject_ids)}, Val subjects: {len(val_subject_ids)}, Test subjects: {len(test_subject_ids)}")
    
    # 加载数据
    train_eeg = []
    train_labels = []
    val_eeg = []
    val_labels = []
    test_eeg = []
    test_labels = []
    
    for subject_id in train_subject_ids:
        eeg_file = args.data_root / f"eeg_data_augment_{subject_id}.npy"
        label_file = args.data_root / f"label_augment_{subject_id}.npy"
        
        eeg_data = np.load(eeg_file)  # (18, 4, N, 300)
        labels = np.load(label_file)  # (N, 10)
        
        # 转换为 (N, 18, 1200)
        eeg_data = eeg_data.transpose(2, 0, 1, 3)  # (N, 18, 4, 300)
        eeg_data = eeg_data.reshape(eeg_data.shape[0], eeg_data.shape[1], -1)  # (N, 18, 1200)
        
        train_eeg.append(eeg_data)
        train_labels.append(labels)
    
    for subject_id in val_subject_ids:
        eeg_file = args.data_root / f"eeg_data_augment_{subject_id}.npy"
        label_file = args.data_root / f"label_augment_{subject_id}.npy"
        
        eeg_data = np.load(eeg_file)  # (18, 4, N, 300)
        labels = np.load(label_file)  # (N, 10)
        
        # 转换为 (N, 18, 1200)
        eeg_data = eeg_data.transpose(2, 0, 1, 3)  # (N, 18, 4, 300)
        eeg_data = eeg_data.reshape(eeg_data.shape[0], eeg_data.shape[1], -1)  # (N, 18, 1200)
        
        val_eeg.append(eeg_data)
        val_labels.append(labels)
    
    for subject_id in test_subject_ids:
        eeg_file = args.data_root / f"eeg_data_augment_{subject_id}.npy"
        label_file = args.data_root / f"label_augment_{subject_id}.npy"
        
        eeg_data = np.load(eeg_file)  # (18, 4, N, 300)
        labels = np.load(label_file)  # (N, 10)
        
        # 转换为 (N, 18, 1200)
        eeg_data = eeg_data.transpose(2, 0, 1, 3)  # (N, 18, 4, 300)
        eeg_data = eeg_data.reshape(eeg_data.shape[0], eeg_data.shape[1], -1)  # (N, 18, 1200)
        
        test_eeg.append(eeg_data)
        test_labels.append(labels)
    
    train_eeg = np.concatenate(train_eeg, axis=0) if train_eeg else np.array([])
    train_labels = np.concatenate(train_labels, axis=0) if train_labels else np.array([])
    val_eeg = np.concatenate(val_eeg, axis=0) if val_eeg else np.array([])
    val_labels = np.concatenate(val_labels, axis=0) if val_labels else np.array([])
    test_eeg = np.concatenate(test_eeg, axis=0) if test_eeg else np.array([])
    test_labels = np.concatenate(test_labels, axis=0) if test_labels else np.array([])
    
    print(f"[Seed {seed}] Train: {len(train_eeg)}, Val: {len(val_eeg)}, Test: {len(test_eeg)}")
    
    # 创建数据集
    train_dataset = DMERDataset(train_eeg, train_labels, augment=True)
    val_dataset = DMERDataset(val_eeg, val_labels, augment=False)
    test_dataset = DMERDataset(test_eeg, test_labels, augment=False)
    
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
    
    # 构建模型
    model = build_model(args.checkpoint, device, num_classes=NUM_CLASSES)
    
    # 使用KL散度损失
    criterion = nn.KLDivLoss(reduction='batchmean')
    
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    
    best_state = None
    best_metric = np.inf  # 对于KL散度，越小越好
    history = []
    
    # 训练循环
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        
        for batch_idx, (x, y) in enumerate(train_loader):
            x = x.to(device, non_blocking=True).float()
            y = y.to(device, non_blocking=True)
            
            # 检查输入数据是否包含异常值
            if torch.isnan(x).any() or torch.isinf(x).any():
                print(f"[Warning] NaN/Inf in input data at epoch {epoch}, batch {batch_idx}, skipping")
                continue
            
            logits = model(x)
            
            # 检查模型输出是否包含NaN/Inf
            if torch.isnan(logits).any() or torch.isinf(logits).any():
                print(f"[Error] NaN/Inf in model output at epoch {epoch}, batch {batch_idx}, skipping")
                continue
            
            # KL散度损失需要log_softmax
            log_probs = F.log_softmax(logits, dim=1)
            loss = criterion(log_probs, y)
            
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
        
        # 评估
        val_metrics = evaluate(model, val_loader, device, criterion)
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
            f"ValKL={val_metrics['kl']:.4f} "
            f"ValCosine={val_metrics['cosine']:.4f} "
            f"ValIntersection={val_metrics['intersection']:.4f}"
        )
        
        # 保存最佳模型（基于KL散度，越小越好）
        if val_metrics["kl"] < best_metric:
            best_metric = val_metrics["kl"]
            best_state = {k: v.float().cpu() for k, v in model.state_dict().items()}
    
    # 加载最佳模型并最终评估
    if best_state is None:
        best_state = {k: v.float().cpu() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    
    val_metrics = evaluate(model, val_loader, device, criterion)
    test_metrics = evaluate(model, test_loader, device, criterion)
    
    return {
        "seed": seed,
        "val": val_metrics,
        "test": test_metrics,
        "history": history,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune EEGPT on DMER dataset.")
    parser.add_argument(
        "--data_root",
        type=Path,
        default=Path("/data3/liutong/data/DMER"),
        help="Path to DMER data directory.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoint/eegpt_mcae_58chs_4s_large4E.ckpt"),
        help="Path to pretrained EEGPT checkpoint.",
    )
    parser.add_argument("--output_dir", type=Path, default=Path("experiments/dmer"))
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--grad_clip", type=float, default=0.5)
    parser.add_argument("--num_workers", type=int, default=4)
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
    
    # 计算平均值和标准差
    tests = [res["test"] for res in all_results]
    summary = {}
    for metric in ["chebyshev", "clark", "canberra", "kl", "cosine", "intersection"]:
        values = [t[metric] for t in tests]
        summary[metric] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
            "values": values,
        }
        print(f"\n{metric}: {summary[metric]['mean']:.4f} ± {summary[metric]['std']:.4f}")
    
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
    print(f"\n[Done] Summary written to {summary_path}")


if __name__ == "__main__":
    main()

