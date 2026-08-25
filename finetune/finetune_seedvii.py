#!/usr/bin/env python3
"""
Linear Probing on SEED-VII using pre-trained EEGDM.
- Data: One-time load + global/channel-wise Z-score, optional GPU pin; tensor container Dataset.
- Architecture: 62->19 channel adapter, frozen backbone, Max+Avg+Self-Attn pool, MLP 2048, label smoothing.
- Training: Early stop 10, lr 1e-4 warmup 10, class weights; 3 runs share same in-memory data.
- Metrics: Balanced Accuracy, Cohen's Kappa, Weighted F1 (mean ± std).
"""

import os
import sys
import argparse
import logging
import pickle
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset
from glob import glob
from sklearn.metrics import (
    balanced_accuracy_score,
    cohen_kappa_score,
    f1_score,
)

# Project root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import EEG_DiT_models

# SEED-VII: 7 emotions (0-6)
EMOTION_NAMES = ["Disgust", "Fear", "Sad", "Neutral", "Happy", "Anger", "Surprise"]
NUM_CLASSES = 7
INPUT_CHANNELS = 62
INPUT_TIME_LEN = 800
PATCH_SIZE = 200
ENCODER_EMB_SIZE = 512


def get_1d_sincos_pos_embed(embed_dim, pos):
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.0
    omega = 1.0 / 10000**omega
    pos = pos.reshape(-1)
    out = np.einsum("m,d->md", pos, omega)
    emb_sin = np.sin(out)
    emb_cos = np.cos(out)
    return np.concatenate([emb_sin, emb_cos], axis=1)


class PatchEmbedding(nn.Module):
    """Reuse pretrained proj; pos_embed for (in_channels * num_patches) tokens."""

    def __init__(self, vit_encoder, in_channels, patch_size, emb_size, signal_length):
        super().__init__()
        self.patch_size = patch_size
        self.signal_length = signal_length
        self.emb_size = emb_size
        self.proj = vit_encoder.patch_embed.proj
        num_patches_per_channel = signal_length // patch_size
        total_tokens = in_channels * num_patches_per_channel
        self.pos_embed = nn.Parameter(torch.randn(total_tokens, emb_size))

    def init_pos_embed_sincos(self):
        pos_embed = get_1d_sincos_pos_embed(
            self.pos_embed.shape[-1], np.arange(self.pos_embed.shape[0])
        )
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float())

    def forward(self, x):
        B, C, L = x.shape
        tokens = []
        for i in range(C):
            channel_tokens = (
                self.proj(x[:, i : i + 1, :]).flatten(2).transpose(1, 2)
            )
            tokens.append(channel_tokens)
        x = torch.cat(tokens, dim=1)
        x = x + self.pos_embed
        return x


# Pretrained encoder uses 19 channels; SEED-VII has 62 -> channel adapter 62->19
PRETRAIN_CHANNELS = 19
# Pooling: mean(512) + max(512) + self-attn context(512) = 1536
POOLED_DIM = ENCODER_EMB_SIZE * 3
HEAD_HIDDEN = 2048


class SelfAttentionPooling(nn.Module):
    """Learned query, attention over tokens -> single context vector (B, N, D) -> (B, D)."""

    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.q = nn.Parameter(torch.randn(1, 1, dim) * 0.02)

    def forward(self, x):
        # x: (B, N, D)
        scores = (x * self.q).sum(dim=-1, keepdim=True)
        attn = scores.softmax(dim=1)
        return (attn * x).sum(dim=1)


class EEGLinearHead(nn.Module):
    """
    Channel adapter 62->19 (trainable) -> frozen backbone -> Max+Avg+SelfAttn pool -> LayerNorm -> MLP(2048)->7.
    """

    def __init__(self, vit_encoder, input_size, in_channels_raw, segment_size, num_classes, dropout=0.5, freeze_backbone=True):
        super().__init__()
        self.channel_adapter = nn.Conv1d(in_channels_raw, PRETRAIN_CHANNELS, kernel_size=1)
        self.patch_embed = PatchEmbedding(
            vit_encoder, PRETRAIN_CHANNELS, segment_size, ENCODER_EMB_SIZE, input_size
        )
        self.transformer = vit_encoder.transformer
        self.norm = nn.LayerNorm(ENCODER_EMB_SIZE)
        self.attn_pool = SelfAttentionPooling(ENCODER_EMB_SIZE)
        self.head_norm = nn.LayerNorm(POOLED_DIM)
        self.head = nn.Sequential(
            nn.Linear(POOLED_DIM, HEAD_HIDDEN),
            nn.BatchNorm1d(HEAD_HIDDEN),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(HEAD_HIDDEN, num_classes),
        )
        # freeze_backbone=True  -> linear probing (frozen encoder + linear head)
        # freeze_backbone=False -> full fine-tuning (unfrozen encoder)
        if freeze_backbone:
            self._freeze_backbone()
        if hasattr(self.patch_embed, "init_pos_embed_sincos"):
            self.patch_embed.init_pos_embed_sincos()

    def _freeze_backbone(self):
        for param in self.patch_embed.parameters():
            param.requires_grad = False
        for param in self.transformer.parameters():
            param.requires_grad = False
        for param in self.norm.parameters():
            param.requires_grad = False

    def forward(self, x):
        x = self.channel_adapter(x)
        x = self.patch_embed(x)
        if isinstance(self.transformer, nn.Sequential):
            x = self.transformer(x)
        else:
            x = self.transformer(x).last_hidden_state
        x = self.norm(x)
        x_mean = x.mean(dim=1)
        x_max = x.max(dim=1)[0]
        x_attn = self.attn_pool(x)
        x = torch.cat([x_mean, x_max, x_attn], dim=-1)
        x = self.head_norm(x)
        return self.head(x)


# ---------------------------------------------------------------------------
# SEED-VII Data: one-time load, pre-normalize, tensor container, optional GPU pin
# ---------------------------------------------------------------------------

class SEEDVIIDataset(Dataset):
    """Simple tensor container; data already normalized. Optionally pin data to device (use num_workers=0)."""

    def __init__(self, data, labels, subject_ids=None, device=None):
        assert isinstance(data, torch.Tensor) and data.dtype == torch.float32
        assert isinstance(labels, torch.Tensor) and labels.dtype in (torch.long, torch.int64)
        self.data = data.to(device) if device is not None else data
        self.labels = labels
        self.subject_ids = subject_ids
        self._on_device = device is not None

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        x = self.data[idx]
        y = self.labels[idx].item() if self.labels.dim() > 0 else int(self.labels)
        if self.subject_ids is not None:
            sid = self.subject_ids[idx]
            sid = sid.item() if hasattr(sid, "item") else int(sid)
            return x, y, sid
        return x, y


def load_seedvii_subject_pkl(pkl_path):
    """Load one subject pkl. Returns (data, labels) with data (N, 62, 800), labels (N,) 0-6."""
    with open(pkl_path, "rb") as f:
        obj = pickle.load(f)
    if isinstance(obj, dict):
        data = obj.get("eeg_data", obj.get("data", obj.get("X", None)))
        labels = obj.get("labels", obj.get("label", obj.get("y", None)))
        if data is None or labels is None:
            raise KeyError(
                f"Expected 'eeg_data'/'data' and 'labels' in {pkl_path}, got keys: {list(obj.keys())}"
            )
    else:
        raise TypeError(f"Unsupported pkl format: {type(obj)}")
    data = np.asarray(data, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int64).ravel()
    if data.ndim == 2:
        data = data[np.newaxis, :, :]
    if data.shape[1] != INPUT_CHANNELS or data.shape[2] != INPUT_TIME_LEN:
        raise ValueError(
            f"Expected shape (N, {INPUT_CHANNELS}, {INPUT_TIME_LEN}), got {data.shape}"
        )
    if len(labels) != len(data):
        raise ValueError(f"Length mismatch: data {len(data)} vs labels {len(labels)}")
    return data, labels


def zscore_channel_wise(data_np):
    """In-place channel-wise Z-score: for each channel c, (x - mean_c) / std_c over all samples and time."""
    data_np = np.asarray(data_np, dtype=np.float32)
    for c in range(data_np.shape[1]):
        ch = data_np[:, c, :]
        mean_c = ch.mean()
        std_c = ch.std()
        if std_c > 1e-8:
            data_np[:, c, :] = (ch - mean_c) / std_c
        else:
            data_np[:, c, :] = ch - mean_c
    return data_np


def load_seedvii_all(data_dir, normalize="channel", return_tensors=True):
    """
    Load all subject_*.pkl; apply global or channel-wise Z-score once; optionally return torch tensors.
    Returns: (data, labels, subject_ids)
      - data: (N, 62, 800) float32 tensor [or ndarray if return_tensors=False]
      - labels: (N,) int64 tensor [or ndarray]
      - subject_ids: (N,) int64 ndarray for splitting
    """
    pattern = os.path.join(data_dir, "subject_*.pkl")
    files = sorted(glob(pattern))
    if not files:
        raise FileNotFoundError(f"No subject_*.pkl found in {data_dir}")
    all_data = []
    all_labels = []
    all_subject_ids = []
    for pkl_path in files:
        base = os.path.basename(pkl_path)
        try:
            sid = int(base.replace("subject_", "").replace(".pkl", ""))
        except ValueError:
            sid = len(all_subject_ids) + 1
        data, labels = load_seedvii_subject_pkl(pkl_path)
        n = len(data)
        all_data.append(data)
        all_labels.append(labels)
        all_subject_ids.append(np.full(n, sid, dtype=np.int64))
    all_data = np.concatenate(all_data, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)
    all_subject_ids = np.concatenate(all_subject_ids, axis=0)

    if normalize == "channel":
        all_data = zscore_channel_wise(all_data)
    elif normalize == "global":
        mean, std = all_data.mean(), all_data.std()
        if std > 1e-8:
            all_data = ((all_data - mean) / std).astype(np.float32)
        else:
            all_data = (all_data - mean).astype(np.float32)

    if return_tensors:
        all_data = torch.from_numpy(all_data)
        all_labels = torch.from_numpy(all_labels)
    return all_data, all_labels, all_subject_ids


def subject_wise_split(all_subject_ids, n_train=14, n_val=3, n_test=3, seed=42):
    """
    Split by subject: n_train + n_val + n_test = 20.
    all_subject_ids: (N,) array (numpy or tensor).
    Returns: train_idx, val_idx, test_idx, train_subs, val_subs, test_subs (indices are numpy).
    """
    if hasattr(all_subject_ids, "numpy"):
        all_subject_ids = all_subject_ids.numpy()
    all_subject_ids = np.asarray(all_subject_ids)
    assert n_train + n_val + n_test == 20
    rng = np.random.default_rng(seed)
    unique_subjects = np.unique(all_subject_ids)
    unique_subjects = rng.permutation(unique_subjects)
    train_subs = unique_subjects[:n_train]
    val_subs = unique_subjects[n_train : n_train + n_val]
    test_subs = unique_subjects[n_train + n_val :]
    train_idx = np.where(np.isin(all_subject_ids, train_subs))[0]
    val_idx = np.where(np.isin(all_subject_ids, val_subs))[0]
    test_idx = np.where(np.isin(all_subject_ids, test_subs))[0]
    return train_idx, val_idx, test_idx, train_subs, val_subs, test_subs


def compute_class_weights(labels, num_classes=7):
    """Inverse frequency class weights for CrossEntropyLoss; labels: numpy or tensor."""
    if hasattr(labels, "numpy"):
        labels = labels.numpy()
    labels = np.asarray(labels).ravel()
    counts = np.bincount(labels, minlength=num_classes)
    counts = np.maximum(counts, 1)
    weights = 1.0 / counts
    weights = weights / weights.sum() * num_classes
    return torch.tensor(weights, dtype=torch.float32)


def create_logger(logging_dir):
    os.makedirs(logging_dir, exist_ok=True)
    log_file = os.path.join(logging_dir, "log.txt")
    logger = logging.getLogger("linear_probing_seedvii")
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


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def apply_augmentation(data, noise_std=0.02, channel_mask_ratio=0.1, time_mask_ratio=0.05, channel_mask_prob=0.3, time_mask_prob=0.3):
    """
    Training-time augmentation: Gaussian noise + optional channel / time masking.
    data: (B, C, T) on device.
    """
    if noise_std > 0:
        data = data + torch.randn_like(data, device=data.device) * noise_std
    B, C, T = data.shape
    if channel_mask_ratio > 0 and torch.rand(1).item() < channel_mask_prob:
        n_mask = max(1, int(C * channel_mask_ratio))
        idx = torch.randperm(C, device=data.device)[:n_mask]
        data = data.clone()
        data[:, idx, :] = 0.0
    if time_mask_ratio > 0 and torch.rand(1).item() < time_mask_prob:
        n_mask = max(1, int(T * time_mask_ratio))
        start = torch.randint(0, max(1, T - n_mask), (1,), device=data.device).item()
        data = data.clone()
        data[:, :, start : start + n_mask] = 0.0
    return data


def train_one_epoch(model, train_loader, criterion, optimizer, device, augment=True, noise_std=0.02):
    model.train()
    total_loss, n_batches = 0.0, 0
    for batch in train_loader:
        if len(batch) == 3:
            data, label, _ = batch
        else:
            data, label = batch
        data = data.to(device, non_blocking=True).float()
        label = label.to(device, non_blocking=True).long().view(-1)
        if augment and model.training:
            data = apply_augmentation(data, noise_std=noise_std)
        optimizer.zero_grad()
        out = model(data)
        loss = criterion(out, label)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item()
        n_batches += 1
    return total_loss / max(n_batches, 1)


def evaluate(model, loader, device):
    model.eval()
    all_labels = []
    all_preds = []
    with torch.no_grad():
        for batch in loader:
            if len(batch) == 3:
                data, label, _ = batch
            else:
                data, label = batch
            data = data.to(device).float()
            label = label.cpu().numpy().ravel()
            out = model(data)
            preds = out.argmax(dim=1).cpu().numpy()
            all_labels.extend(label)
            all_preds.extend(preds)
    return np.array(all_labels), np.array(all_preds)


def compute_metrics(labels, preds):
    ba = balanced_accuracy_score(labels, preds)
    kappa = cohen_kappa_score(labels, preds)
    wf1 = f1_score(labels, preds, average="weighted", zero_division=0)
    return ba, kappa, wf1


def train_run(
    vit_encoder,
    train_loader,
    val_loader,
    test_loader,
    device,
    args,
    run_idx,
    logger,
    class_weights=None,
):
    model = EEGLinearHead(
        vit_encoder,
        input_size=INPUT_TIME_LEN,
        in_channels_raw=INPUT_CHANNELS,
        segment_size=PATCH_SIZE,
        num_classes=NUM_CLASSES,
        dropout=args.dropout,
        freeze_backbone=not args.finetune,
    )
    model = model.to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if logger:
        logger.info(
            f"  Run {run_idx} | Total params: {total_params:,} | Trainable: {trainable_params:,}"
        )

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    warmup_epochs = getattr(args, "warmup_epochs", 10)
    T_max = max(1, args.epochs - warmup_epochs)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=T_max, eta_min=1e-6
    )
    weight = class_weights.to(device) if class_weights is not None else None
    criterion = nn.CrossEntropyLoss(weight=weight, label_smoothing=getattr(args, "label_smoothing", 0.1))

    best_val_ba = 0.0
    best_state = None
    early_stop_patience = getattr(args, "early_stop_patience", 10)
    no_improve_epochs = 0

    for epoch in range(args.epochs):
        if epoch < warmup_epochs:
            warmup_scale = (epoch + 1) / warmup_epochs
            for g in optimizer.param_groups:
                g["lr"] = args.lr * warmup_scale
        else:
            scheduler.step()

        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
            augment=True, noise_std=getattr(args, "augment_noise_std", 0.02),
        )
        labels_v, preds_v = evaluate(model, val_loader, device)
        val_ba, val_kappa, val_wf1 = compute_metrics(labels_v, preds_v)
        if logger:
            current_lr = optimizer.param_groups[0]["lr"]
            logger.info(
                f"  Run {run_idx} | Epoch {epoch + 1}/{args.epochs} | lr={current_lr:.2e} | "
                f"Train Loss: {train_loss:.4f} | Val BA: {val_ba:.4f} | Val Kappa: {val_kappa:.4f} | Val W-F1: {val_wf1:.4f}"
            )
        if val_ba > best_val_ba:
            best_val_ba = val_ba
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve_epochs = 0
            if logger:
                logger.info(f"  Run {run_idx} | New best Val BA: {best_val_ba:.4f} (checkpoint saved)")
        else:
            no_improve_epochs += 1
        if no_improve_epochs >= early_stop_patience:
            if logger:
                logger.info(f"  Run {run_idx} | Early stopping at epoch {epoch + 1} (no improvement for {early_stop_patience} epochs)")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    labels_t, preds_t = evaluate(model, test_loader, device)
    return compute_metrics(labels_t, preds_t)


def main():
    parser = argparse.ArgumentParser(
        description="SEED-VII downstream on EEGDM (--finetune for full fine-tuning, default frozen-encoder linear probing)"
    )
    parser.add_argument(
        "--ckpt",
        type=str,
        default="",
        help="Path to EEGDM checkpoint (e.g. ./xxx.pt or checkpoints/xxx.pt in current dir)",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="/data3/liutong/data/SEED-VII/SEED-VII-processed",
        help="Path to SEED-VII-processed (subject_*.pkl)",
    )
    parser.add_argument(
        "--results_dir",
        type=str,
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "linear_probing_seedvii"),
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument(
        "--finetune",
        action="store_true",
        help="Unfreeze the backbone for full fine-tuning (default: frozen encoder = linear probing)",
    )
    parser.add_argument("--warmup_epochs", type=int, default=10)
    parser.add_argument("--augment_noise_std", type=float, default=0.02)
    parser.add_argument("--early_stop_patience", type=int, default=10)
    parser.add_argument("--label_smoothing", type=float, default=0.1)
    parser.add_argument("--pin_data_to_gpu", action="store_true", help="Pin full dataset to GPU (set num_workers=0)")
    parser.add_argument("--normalize", type=str, default="channel", choices=("channel", "global"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_runs", type=int, default=3)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--n_train", type=int, default=14)
    parser.add_argument("--n_val", type=int, default=3)
    parser.add_argument("--n_test", type=int, default=3)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    os.makedirs(args.results_dir, exist_ok=True)
    exp_index = len(glob(os.path.join(args.results_dir, "*")))
    mode = "FineTune" if args.finetune else "LinearProbing"
    exp_dir = os.path.join(args.results_dir, f"{exp_index:03d}-SEEDVII_{mode}")
    os.makedirs(exp_dir, exist_ok=True)
    logger = create_logger(exp_dir)

    logger.info("=" * 60)
    logger.info("SEED-VII downstream on EEGDM (7-class emotion)")
    logger.info("Mode: {} (encoder {})".format("Fine-tuning" if args.finetune else "Linear probing",
                                                "unfrozen" if args.finetune else "frozen"))
    logger.info("Protocol: Subject-wise 14:3:3, 3 runs, lr 1e-4 warmup 10, early stop 10, class weights + label_smoothing 0.1")
    logger.info("=" * 60)

    # Load SEED-VII once: tensors + pre Z-score (channel-wise); same data for all runs
    logger.info(f"Loading SEED-VII from {args.data_dir} (one-time load + {args.normalize} Z-score) ...")
    all_data, all_labels, all_subject_ids = load_seedvii_all(
        args.data_dir, normalize=args.normalize, return_tensors=True
    )
    n_samples = all_data.shape[0]
    n_subjects = len(np.unique(all_subject_ids))
    logger.info(f"Total samples: {n_samples}, subjects: {n_subjects} (data on CPU as float32 tensor)")

    # Load pretrained encoder (current directory = script dir)
    root_dir = os.path.dirname(os.path.abspath(__file__))
    ckpt_path = args.ckpt.strip()
    if not ckpt_path or not os.path.isfile(ckpt_path):
        for candidate in [
            os.path.join(root_dir, "best.pt"),
            os.path.join(root_dir, "0320000.pt"),
            os.path.join(root_dir, "checkpoint.pt"),
            os.path.join(root_dir, "checkpoints", "0320000.pt"),
            os.path.join(root_dir, "checkpoints", "best.pt"),
        ]:
            if os.path.isfile(candidate):
                ckpt_path = candidate
                break
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(
            f"EEGDM checkpoint not found. Please set --ckpt to your .pt file (e.g. in current dir: {root_dir})"
        )
    logger.info(f"Loading pretrained encoder from: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt.get("model", ckpt)
    pretrained = EEG_DiT_models["EEG_DiT_large"](
        input_size=6000, in_channels=19, segment_size=200, Encoder_type="EEG_ViT_large"
    )
    pretrained.load_state_dict(state, strict=False)
    vit_encoder = pretrained.y_embedder.vit_encoder
    del pretrained, ckpt, state
    torch.cuda.empty_cache()

    # Single full dataset (tensor container); optional GPU pin -> num_workers must be 0
    pin_device = device if getattr(args, "pin_data_to_gpu", False) and device.type == "cuda" else None
    if pin_device is not None:
        logger.info("Pinning dataset to GPU (num_workers=0).")
    num_workers = 0 if pin_device is not None else args.num_workers
    full_dataset = SEEDVIIDataset(all_data, all_labels, all_subject_ids, device=pin_device)

    def _collate(batch):
        if len(batch[0]) == 3:
            data = torch.stack([b[0] for b in batch])
            labels = torch.tensor([b[1] for b in batch], dtype=torch.long, device=data.device)
            sids = [b[2] for b in batch]
            return data, labels, sids
        data = torch.stack([b[0] for b in batch])
        labels = torch.tensor([b[1] for b in batch], dtype=torch.long, device=data.device)
        return data, labels

    all_ba, all_kappa, all_wf1 = [], [], []
    seeds = [args.seed + r for r in range(args.n_runs)]

    for run_idx, run_seed in enumerate(seeds):
        set_seed(run_seed)
        # Only split indices change per run; data stays in memory
        train_idx, val_idx, test_idx, train_s, val_s, test_s = subject_wise_split(
            all_subject_ids,
            n_train=args.n_train, n_val=args.n_val, n_test=args.n_test,
            seed=run_seed,
        )
        train_dataset = Subset(full_dataset, train_idx)
        val_dataset = Subset(full_dataset, val_idx)
        test_dataset = Subset(full_dataset, test_idx)

        class_weights = compute_class_weights(all_labels[train_idx], num_classes=NUM_CLASSES)

        if logger:
            logger.info(
                f"  Run {run_idx + 1} | Train subjects: {train_s.tolist()} | Val: {val_s.tolist()} | Test: {test_s.tolist()}"
            )
            logger.info(f"  Run {run_idx + 1} | Train: {len(train_dataset)} | Val: {len(val_dataset)} | Test: {len(test_dataset)}")

        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=(torch.cuda.is_available() and pin_device is None),
            collate_fn=_collate,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=_collate,
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=_collate,
        )

        test_ba, test_kappa, test_wf1 = train_run(
            vit_encoder, train_loader, val_loader, test_loader, device, args, run_idx + 1, logger,
            class_weights=class_weights,
        )
        all_ba.append(test_ba)
        all_kappa.append(test_kappa)
        all_wf1.append(test_wf1)
        logger.info(
            f"  Run {run_idx + 1} Test | BA: {test_ba:.4f} | Kappa: {test_kappa:.4f} | Weighted F1: {test_wf1:.4f}"
        )
        torch.cuda.empty_cache()

    mean_ba = np.mean(all_ba)
    std_ba = np.std(all_ba)
    mean_kappa = np.mean(all_kappa)
    std_kappa = np.std(all_kappa)
    mean_wf1 = np.mean(all_wf1)
    std_wf1 = np.std(all_wf1)

    logger.info("")
    logger.info("=" * 60)
    logger.info("SEED-VII Linear Probing Results (mean ± std over {} runs)".format(args.n_runs))
    logger.info("=" * 60)
    logger.info("Balanced Accuracy:  {:.2f} ± {:.2f}".format(mean_ba * 100, std_ba * 100))
    logger.info("Cohen's Kappa:      {:.2f} ± {:.2f}".format(mean_kappa * 100, std_kappa * 100))
    logger.info("Weighted F1:        {:.2f} ± {:.2f}".format(mean_wf1 * 100, std_wf1 * 100))
    logger.info("=" * 60)

    print("")
    print("=" * 60)
    print("SEED-VII Linear Probing – Final Results (mean ± standard deviation)")
    print("=" * 60)
    print("Balanced Accuracy:  {:.2f} ± {:.2f}".format(mean_ba * 100, std_ba * 100))
    print("Cohen's Kappa:      {:.2f} ± {:.2f}".format(mean_kappa * 100, std_kappa * 100))
    print("Weighted F1:        {:.2f} ± {:.2f}".format(mean_wf1 * 100, std_wf1 * 100))
    print("=" * 60)

    results_path = os.path.join(exp_dir, "results.txt")
    with open(results_path, "w") as f:
        f.write("Linear Probing SEED-VII (7-class emotion)\n")
        f.write("Protocol: Subject-wise 14:3:3, 3 runs, lr 1e-4 warmup 10, early stop 10, channel Z-score + 62->19 adapter + AttnPool + MLP2048 + class weights + label_smoothing\n")
        f.write("=" * 60 + "\n")
        for i in range(args.n_runs):
            f.write(
                "Run {}: BA={:.4f}, Kappa={:.4f}, Weighted F1={:.4f}\n".format(
                    i + 1, all_ba[i], all_kappa[i], all_wf1[i]
                )
            )
        f.write("=" * 60 + "\n")
        f.write("Balanced Accuracy:  {:.2f} ± {:.2f}\n".format(mean_ba * 100, std_ba * 100))
        f.write("Cohen's Kappa:      {:.2f} ± {:.2f}\n".format(mean_kappa * 100, std_kappa * 100))
        f.write("Weighted F1:        {:.2f} ± {:.2f}\n".format(mean_wf1 * 100, std_wf1 * 100))
    logger.info("Results saved to {}".format(results_path))


if __name__ == "__main__":
    main()
