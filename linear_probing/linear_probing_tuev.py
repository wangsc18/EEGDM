#!/usr/bin/env python3
"""
Linear Probing on TUEV Dataset using pre-trained EEGDM.

- Environment: conda env env_eeg.
- Model: Load pre-trained EEGDM from current directory; freeze backbone.
- Head: Enhanced MLP (1024-512-6) with LayerNorm and GELU.
- Data: /data3/liyh/TUEV_refine, one-time load to RAM, dataset-level Z-score (mean/std on train, apply to all).
- Loss: CrossEntropyLoss with class weights (inverse-freq) + Label Smoothing (0.05).
- Channel: Depthwise Conv + Pointwise 16->19. Pooling: GAP+GMP+Attn with Dropout(0.3) before pool.
- Protocol: 3 runs, 60 epochs, OneCycleLR (ref Encoder_finetune), class weights 1/count.
- Metrics: Balanced Accuracy, Cohen's Kappa, Weighted F1. Output: 平均值 ± 标准差 (mean ± std).
- Saves best validation checkpoint for final testing.
"""

import os
import sys
import argparse
import logging
import pickle
from glob import glob
from typing import Dict, Tuple, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
from torch.optim.lr_scheduler import OneCycleLR
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score

# Project root for imports
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))
sys.path.insert(0, REPO_ROOT)
from model import EEG_DiT_models


NUM_CLASSES = 6
INPUT_CHANNELS_TUEV = 16
INPUT_TIME_LEN = 1000  # 5s @ 200 Hz
PATCH_SIZE = 200
ENCODER_EMB_SIZE = 512
PRETRAIN_CHANNELS = 19


def create_logger(logging_dir: str) -> logging.Logger:
    os.makedirs(logging_dir, exist_ok=True)
    log_file = os.path.join(logging_dir, "log.txt")
    logger = logging.getLogger("linear_probing_tuev")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("[%(asctime)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def get_1d_sincos_pos_embed(embed_dim: int, pos: np.ndarray) -> np.ndarray:
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.0
    omega = 1.0 / (10000 ** omega)
    pos = pos.reshape(-1)
    out = np.einsum("m,d->md", pos, omega)
    emb_sin = np.sin(out)
    emb_cos = np.cos(out)
    return np.concatenate([emb_sin, emb_cos], axis=1)


class PatchEmbedding(nn.Module):
    """Reuse pretrained proj; create new pos_embed for (in_channels * num_patches) tokens."""

    def __init__(self, vit_encoder, in_channels: int, patch_size: int, emb_size: int, signal_length: int):
        super().__init__()
        self.patch_size = patch_size
        self.signal_length = signal_length
        self.emb_size = emb_size
        self.proj = vit_encoder.patch_embed.proj
        pretrained_patch_size = self.proj.kernel_size[0]
        num_patches_per_channel = signal_length // pretrained_patch_size
        total_tokens = in_channels * num_patches_per_channel
        self.pos_embed = nn.Parameter(torch.randn(total_tokens, emb_size))

    def init_pos_embed_sincos(self) -> None:
        pos_embed = get_1d_sincos_pos_embed(self.pos_embed.shape[-1], np.arange(self.pos_embed.shape[0]))
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _ = x.shape
        tokens = []
        for i in range(c):
            channel_tokens = self.proj(x[:, i : i + 1, :]).flatten(2).transpose(1, 2)
            tokens.append(channel_tokens)
        x = torch.cat(tokens, dim=1)
        x = x + self.pos_embed
        return x


class SelfAttentionPooling(nn.Module):
    """Learned query, attention over tokens -> single context vector (B, N, D) -> (B, D)."""

    def __init__(self, dim: int):
        super().__init__()
        self.q = nn.Parameter(torch.randn(1, 1, dim) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scores = (x * self.q).sum(dim=-1, keepdim=True)
        attn = scores.softmax(dim=1)
        return (attn * x).sum(dim=1)


class ChannelAdapterDepthwise(nn.Module):
    """
    Map 16 EEG channels -> 19 using depthwise conv (capture spatial/temporal structure) + pointwise.
    Replaces plain Linear(16,19) to better preserve physiological structure.
    """

    def __init__(self, in_channels: int = 16, out_channels: int = 19, kernel_size: int = 5):
        super().__init__()
        self.depthwise = nn.Conv1d(in_channels, in_channels, kernel_size=kernel_size, padding=kernel_size // 2, groups=in_channels)
        self.pointwise = nn.Conv1d(in_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 16, L)
        x = self.depthwise(x)
        x = self.pointwise(x)
        return x


class TUEVClassificationHead(nn.Module):
    """
    Frozen EEGDM backbone + Enhanced MLP Head (1024-512-6) with LayerNorm and GELU.
    Input: (B, 16, 1000). Channel: Depthwise+Pointwise 16->19. Pooling: GAP + GMP + Attn, with Dropout(0.3) before pool.
    """

    def __init__(
        self,
        vit_encoder,
        input_size: int,
        in_channels_raw: int,
        segment_size: int,
        num_classes: int,
        dropout: float = 0.3,
        head_type: str = "mlp",
    ):
        super().__init__()
        self.channel_adapter = ChannelAdapterDepthwise(in_channels_raw, PRETRAIN_CHANNELS)
        self.patch_embed = PatchEmbedding(
            vit_encoder, PRETRAIN_CHANNELS, segment_size, ENCODER_EMB_SIZE, input_size
        )
        self.transformer = vit_encoder.transformer
        self.norm = nn.LayerNorm(ENCODER_EMB_SIZE)
        self.dropout_before_pool = nn.Dropout(0.2)
        self.attn_pool = SelfAttentionPooling(ENCODER_EMB_SIZE)
        pooled_dim = ENCODER_EMB_SIZE * 3  # 1536: GAP + GMP + attn
        if head_type == "linear":
            self.head = nn.Linear(pooled_dim, num_classes)
        elif head_type == "nonlinear":
            self.head = nn.Sequential(
                nn.Linear(pooled_dim, 256),
                nn.ReLU(),
                nn.Linear(256, num_classes),
            )
        else:  # "mlp" (default, existing behavior)
            self.head = nn.Sequential(
                nn.Linear(pooled_dim, 1024),
                nn.LayerNorm(1024),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(1024, 512),
                nn.LayerNorm(512),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(512, num_classes),
            )
        self._init_head_last_layer()
        self._freeze_backbone()
        self.patch_embed.init_pos_embed_sincos()

    def _init_head_last_layer(self, gain: float = 0.01) -> None:
        """Small init on last linear to stabilize early training (ref Encoder_finetune-style tuning)."""
        for m in self.head.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=1.0)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        last_linear = self.head[-1]
        if isinstance(last_linear, nn.Linear):
            nn.init.xavier_uniform_(last_linear.weight, gain=gain)
            if last_linear.bias is not None:
                nn.init.zeros_(last_linear.bias)

    def _freeze_backbone(self) -> None:
        for p in self.patch_embed.parameters():
            p.requires_grad = False
        for p in self.transformer.parameters():
            p.requires_grad = False
        for p in self.norm.parameters():
            p.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.channel_adapter(x)
        x = self.patch_embed(x)
        if isinstance(self.transformer, nn.Sequential):
            x = self.transformer(x)
        else:
            x = self.transformer(x).last_hidden_state
        x = self.norm(x)
        x = self.dropout_before_pool(x)
        x_mean = x.mean(dim=1)
        x_max = x.max(dim=1)[0]
        x_attn = self.attn_pool(x)
        feats = torch.cat([x_mean, x_max, x_attn], dim=-1)
        return self.head(feats)


class TUEVDataset(Dataset):
    """In-memory TUEV: data (N, 16, 1000), labels (N,) long 0..5."""

    def __init__(self, data: torch.Tensor, labels: torch.Tensor, subject_ids: np.ndarray, device=None):
        assert data.ndim == 3 and data.shape[1] == INPUT_CHANNELS_TUEV and data.shape[2] == INPUT_TIME_LEN
        assert labels.ndim == 1 and labels.dtype in (torch.long, torch.int64)
        self.data = data.to(device) if device is not None else data
        self.labels = labels.to(device) if device is not None else labels
        self.subject_ids = subject_ids

    def __len__(self) -> int:
        return self.data.shape[0]

    def __getitem__(self, idx: int):
        return self.data[idx], self.labels[idx], self.subject_ids[idx]


def _subject_from_path(path: str) -> str:
    """e.g. .../aaaaaaar_00000001-0.pkl -> aaaaaaar_00000001"""
    base = os.path.basename(path)
    return base.rsplit("-", 1)[0]


def load_tuev_all(
    data_root: str,
    train_dir: str = "processed_train",
    eval_dir: str = "processed_eval",
    eps: float = 1e-8,
) -> Tuple[torch.Tensor, torch.Tensor, np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """
    One-time load all TUEV into RAM.
    Returns:
      data: (N, 16, 1000) float32
      labels: (N,) int64 in [0, 5] (TUEV uses 1-6 in pkl, we map to 0-5)
      subject_ids: (N,) object array of subject strings
      split_flag: (N,) int 0=train_pool, 1=test (eval)
      split_info: dict with 'train_indices', 'val_indices', 'test_indices' (filled later after z-score)
    """
    train_path = os.path.join(data_root, train_dir)
    eval_path = os.path.join(data_root, eval_dir)
    if not os.path.isdir(train_path):
        raise FileNotFoundError(f"Train dir not found: {train_path}")
    if not os.path.isdir(eval_path):
        raise FileNotFoundError(f"Eval dir not found: {eval_path}")

    def load_folder(folder: str, is_test: bool) -> Tuple[List[np.ndarray], List[int], List[str]]:
        pkls = sorted(glob(os.path.join(folder, "*.pkl")))
        data_list, label_list, subject_list = [], [], []
        for p in pkls:
            with open(p, "rb") as f:
                s = pickle.load(f)
            sig = s["signal"]  # (16, 1000)
            lab = s["label"]
            if hasattr(lab, "item"):
                lab = int(lab.item())
            else:
                lab = int(np.asarray(lab).flat[0])
            # TUEV labels 1-6 -> 0-5
            lab = lab - 1
            if lab < 0 or lab >= NUM_CLASSES:
                continue
            data_list.append(sig.astype(np.float32))
            label_list.append(lab)
            subject_list.append(_subject_from_path(p))
        return data_list, label_list, subject_list

    train_data, train_labels, train_subjects = load_folder(train_path, is_test=False)
    eval_data, eval_labels, eval_subjects = load_folder(eval_path, is_test=True)
    if not train_data:
        raise ValueError("No training samples found.")
    if not eval_data:
        raise ValueError("No eval samples found.")

    data_all = np.stack(train_data + eval_data, axis=0).astype(np.float32)
    labels_all = np.array(train_labels + eval_labels, dtype=np.int64)
    subject_ids = np.array(train_subjects + eval_subjects, dtype=object)
    n_train_pool = len(train_data)
    split_flag = np.zeros(len(data_all), dtype=np.int32)  # 0 = train pool, 1 = test
    split_flag[n_train_pool:] = 1

    return data_all, labels_all, subject_ids, split_flag, {"n_train_pool": n_train_pool}


def train_val_test_split(
    n_train_pool: int,
    subject_ids: np.ndarray,
    split_flag: np.ndarray,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split train_pool (indices 0..n_train_pool-1) into train/val by subject. Test = indices n_train_pool.."""
    train_pool_idx = np.where(split_flag == 0)[0]
    test_idx = np.where(split_flag == 1)[0]
    subjects_pool = subject_ids[train_pool_idx]
    unique_subjects = np.unique(subjects_pool)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(unique_subjects)
    n_val_sub = max(1, int(len(perm) * val_ratio))
    val_subjects = set(perm[:n_val_sub])
    train_idx = train_pool_idx[np.array([s not in val_subjects for s in subjects_pool])]
    val_idx = train_pool_idx[np.array([s in val_subjects for s in subjects_pool])]
    return train_idx, val_idx, test_idx


def apply_zscore_train_only(
    data: np.ndarray,
    train_idx: np.ndarray,
    eps: float = 1e-8,
) -> Tuple[np.ndarray, float, float]:
    """Compute mean/std on training set only; apply to entire data. Returns (normalized_data, mean, std)."""
    train_data = data[train_idx]
    mean = float(np.mean(train_data))
    std = float(np.std(train_data))
    if std < eps:
        std = eps
    data_norm = ((data - mean) / std).astype(np.float32)
    return data_norm, mean, std


def resolve_ckpt_path(ckpt_arg: str, search_dirs: Tuple[str, ...]) -> str:
    ckpt_path = (ckpt_arg or "").strip()
    if ckpt_path and os.path.isfile(ckpt_path):
        return ckpt_path
    for search_dir in search_dirs:
        for candidate in [
            os.path.join(search_dir, "best.pt"),
            os.path.join(search_dir, "0320000.pt"),
            os.path.join(search_dir, "checkpoint.pt"),
            os.path.join(search_dir, "checkpoints", "0320000.pt"),
            os.path.join(search_dir, "checkpoints", "best.pt"),
        ]:
            if os.path.isfile(candidate):
                return candidate
    raise FileNotFoundError(
        f"EEGDM checkpoint not found. Set --ckpt to a .pt file (searched under {search_dirs})."
    )


def compute_class_weights(
    labels: np.ndarray,
    num_classes: int = NUM_CLASSES,
    mode: str = "inverse_count",
    eps: float = 1.0,
) -> torch.Tensor:
    """
    Class weights for imbalanced data (ref Encoder_finetune).
    inverse_count: weight_c = 1.0 / count_c, then normalize so sum = num_classes.
    inverse_log: weight_c = 1.0 / log(count_c + 1), then normalize.
    """
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64) + eps
    if mode == "inverse_count":
        weights = 1.0 / counts
    else:
        weights = 1.0 / np.log(counts + 1.0)
    weights = weights / weights.sum() * num_classes
    return torch.tensor(weights, dtype=torch.float32)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "Balanced_Accuracy": balanced_accuracy_score(y_true, y_pred),
        "Cohen_Kappa": cohen_kappa_score(y_true, y_pred),
        "Weighted_F1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }


def train_one_epoch(model, loader, optimizer, criterion, device, scheduler=None) -> float:
    model.train()
    total, n = 0.0, 0
    for x, y, _ in loader:
        x = x.to(device, non_blocking=True).float()
        y = y.to(device, non_blocking=True).long()
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        total += loss.item()
        n += 1
    return total / max(n, 1)


@torch.no_grad()
def evaluate(model, loader, device) -> Tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    all_preds, all_labels = [], []
    for x, y, _ in loader:
        x = x.to(device).float()
        logits = model(x)
        preds = logits.argmax(dim=1).cpu().numpy()
        all_preds.append(preds)
        all_labels.append(y.numpy())
    all_preds = np.concatenate(all_preds, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)
    return all_preds, all_labels


def main():
    parser = argparse.ArgumentParser(description="Linear Probing on TUEV (frozen EEGDM + Enhanced MLP 1024-512-6)")
    parser.add_argument("--ckpt", type=str, default="/data3/liyh/pretrain_results/003-EEG_DiT/checkpoints/0320000.pt", help="Path to EEGDM checkpoint.")
    parser.add_argument("--data_dir", type=str, default="/data3/liyh/TUEV_refine", help="TUEV root (processed_train, processed_eval)")
    parser.add_argument("--results_dir", type=str, default=os.path.join(REPO_ROOT, "results", "linear_probing_tuev"))
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--label_smoothing", type=float, default=0.05)
    parser.add_argument("--val_ratio", type=float, default=0.2, help="Fraction of train subjects for validation")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_runs", type=int, default=3)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--pin_data_to_gpu", action="store_true", help="Pin data to GPU (num_workers=0).")
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--head_type", type=str, default="mlp", choices=["linear", "nonlinear", "mlp"],
                        help="Head type: linear (single fc), nonlinear (fc-256-ReLU-fc), mlp (1024-512-6, default).")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    os.makedirs(args.results_dir, exist_ok=True)
    exp_index = len(glob(os.path.join(args.results_dir, "*")))
    exp_dir = os.path.join(args.results_dir, f"{exp_index:03d}-TUEV_LinearProbing")
    os.makedirs(exp_dir, exist_ok=True)
    logger = create_logger(exp_dir)

    logger.info("=" * 70)
    logger.info("Linear Probing on TUEV (6-class, frozen EEGDM + {} Head)".format(
        {"linear": "Linear (FC)", "nonlinear": "Nonlinear (FC-256-ReLU-FC)", "mlp": "MLP (1024-512-6)"}[args.head_type]))
    logger.info("Protocol: Z-score on train only; class weights (1/count); CE + label_smoothing={}; {} runs, {} epochs; OneCycleLR max_lr={}.".format(args.label_smoothing, args.n_runs, args.epochs, args.lr))
    logger.info("Channel: Depthwise+Pointwise 16->19; Pool: GAP+GMP+Attn with Dropout(0.3) before pool.")
    logger.info("Metrics: Balanced Accuracy, Cohen's Kappa, Weighted F1 -> mean ± std")
    logger.info("=" * 70)

    logger.info(f"Loading TUEV from {args.data_dir} (one-time load into RAM) ...")
    data_all, labels_all, subject_ids, split_flag, split_info = load_tuev_all(args.data_dir, eps=args.eps)
    n_train_pool = split_info["n_train_pool"]
    logger.info(f"Total samples: {len(data_all)} (train_pool={n_train_pool}, test={len(data_all)-n_train_pool})")

    ckpt_path = resolve_ckpt_path(args.ckpt, (THIS_DIR, REPO_ROOT))
    logger.info(f"Loading pretrained EEGDM from: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt.get("model", ckpt)
    pretrained = EEG_DiT_models["EEG_DiT_large"](
        input_size=6000, in_channels=19, segment_size=200, Encoder_type="EEG_ViT_large"
    )
    pretrained.load_state_dict(state, strict=False)
    vit_encoder = pretrained.y_embedder.vit_encoder
    del pretrained, ckpt, state
    torch.cuda.empty_cache()

    pin_device = device if args.pin_data_to_gpu and device.type == "cuda" else None
    if pin_device is not None:
        logger.info("Pinning dataset to GPU (num_workers=0).")
    num_workers = 0 if pin_device is not None else args.num_workers

    run_metrics: Dict[str, List[float]] = {"Balanced_Accuracy": [], "Cohen_Kappa": [], "Weighted_F1": []}
    seeds = [args.seed + r for r in range(args.n_runs)]

    for run_i, run_seed in enumerate(seeds, start=1):
        set_seed(run_seed)
        train_idx, val_idx, test_idx = train_val_test_split(
            n_train_pool, subject_ids, split_flag, val_ratio=args.val_ratio, seed=run_seed
        )
        # Z-score: mean/std on training set only, apply to all
        data_norm, z_mean, z_std = apply_zscore_train_only(data_all, train_idx, eps=args.eps)
        logger.info(f"Run {run_i} | Z-score: mean={z_mean:.6f}, std={z_std:.6f} (from train only)")

        dataset = TUEVDataset(
            torch.from_numpy(data_norm),
            torch.from_numpy(labels_all),
            subject_ids,
            device=pin_device,
        )
        train_set = Subset(dataset, train_idx)
        val_set = Subset(dataset, val_idx)
        test_set = Subset(dataset, test_idx)

        def collate(batch):
            x = torch.stack([b[0] for b in batch])
            y = torch.stack([b[1] for b in batch])
            s = [b[2] for b in batch]
            return x, y, s

        train_loader = DataLoader(
            train_set,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=(torch.cuda.is_available() and pin_device is None),
            collate_fn=collate,
        )
        val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=num_workers, collate_fn=collate)
        test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False, num_workers=num_workers, collate_fn=collate)

        class_weights = compute_class_weights(labels_all[train_idx], mode="inverse_count").to(device)
        logger.info(f"Run {run_i} | Class weights (train): {class_weights.cpu().numpy().round(4).tolist()}")

        model = TUEVClassificationHead(
            vit_encoder=vit_encoder,
            input_size=INPUT_TIME_LEN,
            in_channels_raw=INPUT_CHANNELS_TUEV,
            segment_size=PATCH_SIZE,
            num_classes=NUM_CLASSES,
            dropout=0.3,
            head_type=args.head_type,
        ).to(device)

        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logger.info(f"Run {run_i} | Params: total={total_params:,}, trainable={trainable_params:,}")

        criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.label_smoothing)
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=args.lr,
            weight_decay=args.weight_decay,
            betas=(0.9, 0.999),
        )
        scheduler = OneCycleLR(
            optimizer,
            max_lr=args.lr,
            epochs=args.epochs,
            steps_per_epoch=len(train_loader),
            final_div_factor=10,
            pct_start=0.2,
        )

        best_val_ba = -1.0
        best_state = None
        for epoch in range(1, args.epochs + 1):
            train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device, scheduler=scheduler)
            val_preds, val_labels = evaluate(model, val_loader, device)
            val_metrics = compute_metrics(val_labels, val_preds)
            val_ba = val_metrics["Balanced_Accuracy"]
            logger.info(
                f"  Run {run_i} | Epoch {epoch:03d}/{args.epochs} | Train Loss: {train_loss:.6f} | Val BA: {val_ba:.4f} | Val Kappa: {val_metrics['Cohen_Kappa']:.4f} | Val F1: {val_metrics['Weighted_F1']:.4f}"
            )
            if val_ba > best_val_ba:
                best_val_ba = val_ba
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                # Save best checkpoint for this run
                ckpt_save = os.path.join(exp_dir, f"best_run{run_i}.pt")
                torch.save(best_state, ckpt_save)
                logger.info(f"  Run {run_i} | New best val BA {best_val_ba:.4f} -> saved {ckpt_save}")

        if best_state is not None:
            model.load_state_dict(best_state, strict=True)
            logger.info(f"  Run {run_i} | Loaded this run's best val checkpoint for final test.")

        test_preds, test_labels = evaluate(model, test_loader, device)
        test_metrics = compute_metrics(test_labels, test_preds)
        logger.info(
            f"  Run {run_i} | Test BA: {test_metrics['Balanced_Accuracy']:.4f} | Kappa: {test_metrics['Cohen_Kappa']:.4f} | Weighted F1: {test_metrics['Weighted_F1']:.4f}"
        )
        for k in run_metrics:
            run_metrics[k].append(test_metrics[k])

        del model
        torch.cuda.empty_cache()

    logger.info("")
    logger.info("=" * 70)
    logger.info(f"TUEV Linear Probing Results (mean ± std over {args.n_runs} runs)")
    logger.info("=" * 70)
    summary_lines = []
    for k in ["Balanced_Accuracy", "Cohen_Kappa", "Weighted_F1"]:
        vals = np.array(run_metrics[k], dtype=np.float64)
        mean = float(vals.mean())
        std = float(vals.std())
        summary_lines.append(f"{k}: {mean:.2f} ± {std:.2f}")
        logger.info(summary_lines[-1])
    logger.info("=" * 70)

    results_path = os.path.join(exp_dir, "results.txt")
    with open(results_path, "w", encoding="utf-8") as f:
        f.write("Linear Probing TUEV (6-class, frozen EEGDM + {} Head)\n".format(
            {"linear": "Linear (FC)", "nonlinear": "Nonlinear (FC-256-ReLU-FC)", "mlp": "MLP (1024-512-6)"}[args.head_type]))
        f.write("Opt: class weights (1/count), OneCycleLR, label_smoothing=0.05, depthwise 16->19, dropout 0.2 before pool, head small init, 60 ep.\n")
        f.write("=" * 70 + "\n")
        for r in range(args.n_runs):
            f.write(
                "Run {}: BA={:.4f}, Kappa={:.4f}, Weighted_F1={:.4f}\n".format(
                    r + 1,
                    run_metrics["Balanced_Accuracy"][r],
                    run_metrics["Cohen_Kappa"][r],
                    run_metrics["Weighted_F1"][r],
                )
            )
        f.write("=" * 70 + "\n")
        f.write("平均值与标准差 (Mean ± Std):\n")
        for line in summary_lines:
            f.write(line + "\n")
        vals_ba = np.array(run_metrics["Balanced_Accuracy"])
        vals_kappa = np.array(run_metrics["Cohen_Kappa"])
        vals_f1 = np.array(run_metrics["Weighted_F1"])
        f.write("Balanced Accuracy: 平均值={:.4f}, 标准差={:.4f}\n".format(float(vals_ba.mean()), float(vals_ba.std())))
        f.write("Cohen's Kappa:      平均值={:.4f}, 标准差={:.4f}\n".format(float(vals_kappa.mean()), float(vals_kappa.std())))
        f.write("Weighted F1:        平均值={:.4f}, 标准差={:.4f}\n".format(float(vals_f1.mean()), float(vals_f1.std())))
    logger.info(f"Results saved to {results_path}")

    print("\n" + "=" * 70)
    print("TUEV Linear Probing – Final Results (mean ± standard deviation)")
    print("=" * 70)
    for line in summary_lines:
        print(line)
    print("=" * 70)


if __name__ == "__main__":
    main()
