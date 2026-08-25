#!/usr/bin/env python3
"""
Linear Probing on DMER using pre-trained EEGDM (frozen encoder + distribution head).

Protocol (per run):
- Load all 61 subjects into RAM once (shared across runs).
- Subject-wise split: 43 train / 9 val / 9 test.
- Freeze EEGDM backbone; 3-layer MLP head outputs logits; training uses log_softmax + KLDivLoss(batchmean).
- Metrics: predicted distribution clamp+renorm for numerical stability (Clark/KL).
- Training: 30 epochs (default), lr=2e-4, warmup 10, ReduceLROnPlateau, 0.7*KL+0.3*MSE, Clark 与 finetune_EEGPT_DMER 一致.
- Report metrics (mean ± std over 3 runs): Chebyshev(↓), Clark(↓), Canberra(↓), KL(↓), Cosine(↑), Intersection(↑).
"""

import os
import sys
import argparse
import logging
from glob import glob
from typing import Dict, Tuple, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset

# Project root for imports
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))
sys.path.insert(0, REPO_ROOT)
from model import EEG_DiT_models


NUM_CLASSES = 10
INPUT_CHANNELS_RAW = 18
INPUT_TIME_LEN = 1200  # 4 * 300
PATCH_SIZE = 200       # EEGDM pretrain patch size
ENCODER_EMB_SIZE = 512
PRETRAIN_CHANNELS = 19


def create_logger(logging_dir: str) -> logging.Logger:
    os.makedirs(logging_dir, exist_ok=True)
    log_file = os.path.join(logging_dir, "log.txt")
    logger = logging.getLogger("linear_probing_dmer")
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
        # x: (B, C, L)
        b, c, _ = x.shape
        tokens = []
        for i in range(c):
            channel_tokens = self.proj(x[:, i : i + 1, :]).flatten(2).transpose(1, 2)
            tokens.append(channel_tokens)
        x = torch.cat(tokens, dim=1)  # (B, C * n_patches, D)
        x = x + self.pos_embed
        return x


class SelfAttentionPooling(nn.Module):
    """Learned query, attention over tokens -> single context vector (B, N, D) -> (B, D)."""

    def __init__(self, dim: int):
        super().__init__()
        self.q = nn.Parameter(torch.randn(1, 1, dim) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, N, D)
        scores = (x * self.q).sum(dim=-1, keepdim=True)  # (B, N, 1)
        attn = scores.softmax(dim=1)
        return (attn * x).sum(dim=1)


class DistributionKLDivLoss(nn.Module):
    """KL divergence for distribution prediction: input logits, target prob. Uses log_softmax(logits) + KLDivLoss(batchmean)."""

    def __init__(self, reduction: str = "batchmean"):
        super().__init__()
        self.reduction = reduction
        self._kldiv = nn.KLDivLoss(reduction=reduction)

    def forward(self, logits: torch.Tensor, target_prob: torch.Tensor) -> torch.Tensor:
        log_pred = F.log_softmax(logits, dim=-1)
        return self._kldiv(log_pred, target_prob)


class KLPlusMSELoss(nn.Module):
    """Total_Loss = 0.7 * KL_Loss + 0.3 * MSE_Loss. MSE constrains absolute error per dimension (crucial for Clark)."""

    def __init__(self, kl_weight: float = 0.7, mse_weight: float = 0.3):
        super().__init__()
        self.kl_weight = kl_weight
        self.mse_weight = mse_weight
        self._kldiv = nn.KLDivLoss(reduction="batchmean")
        self._mse = nn.MSELoss(reduction="mean")

    def forward(self, logits: torch.Tensor, target_prob: torch.Tensor) -> torch.Tensor:
        pred_prob = F.softmax(logits, dim=-1)
        log_pred = F.log_softmax(logits, dim=-1)
        kl = self._kldiv(log_pred, target_prob)
        mse = self._mse(pred_prob, target_prob)
        return self.kl_weight * kl + self.mse_weight * mse


class EEGDistributionHead(nn.Module):
    """
    Channel adapter (18 -> 19) -> frozen backbone -> pooling -> MLP 1024->512->10.
    Output: logits / temperature (T=0.8 sharpens distribution, suppresses background noise).
    """

    def __init__(self, vit_encoder, input_size: int, in_channels_raw: int, segment_size: int, num_classes: int, dropout: float = 0.3, temperature: float = 0.8):
        super().__init__()
        self.temperature = temperature
        self.channel_adapter = nn.Conv1d(in_channels_raw, PRETRAIN_CHANNELS, kernel_size=1)
        self.patch_embed = PatchEmbedding(
            vit_encoder, PRETRAIN_CHANNELS, segment_size, ENCODER_EMB_SIZE, input_size
        )
        self.transformer = vit_encoder.transformer
        self.norm = nn.LayerNorm(ENCODER_EMB_SIZE)
        self.attn_pool = SelfAttentionPooling(ENCODER_EMB_SIZE)
        pooled_dim = ENCODER_EMB_SIZE * 3  # 1536
        # 1024 -> 512 -> 10; only Dropout(0.05) before last linear for output numerical stability
        self.head = nn.Sequential(
            nn.Linear(pooled_dim, 1024),
            nn.LayerNorm(1024),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(1024, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.05),
            nn.Linear(512, num_classes),
        )
        self._freeze_backbone()
        self.patch_embed.init_pos_embed_sincos()

    def _freeze_backbone(self) -> None:
        for p in self.patch_embed.parameters():
            p.requires_grad = False
        for p in self.transformer.parameters():
            p.requires_grad = False
        for p in self.norm.parameters():
            p.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 18, 1200) -> logits (B, 10), then temperature scaling for sharper distribution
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
        feats = torch.cat([x_mean, x_max, x_attn], dim=-1)
        logits = self.head(feats)
        return logits / self.temperature


class DMERDataset(Dataset):
    """Tensor container for DMER. data: (N, 18, 1200) float32, labels: (N, 10) float32 distributions."""

    def __init__(self, data: torch.Tensor, labels: torch.Tensor, subject_ids: np.ndarray, device=None):
        assert data.dtype == torch.float32 and data.ndim == 3
        assert labels.dtype == torch.float32 and labels.ndim == 2 and labels.shape[1] == NUM_CLASSES
        self.data = data.to(device) if device is not None else data
        self.labels = labels.to(device) if device is not None else labels
        self.subject_ids = subject_ids

    def __len__(self) -> int:
        return self.data.shape[0]

    def __getitem__(self, idx: int):
        return self.data[idx], self.labels[idx], int(self.subject_ids[idx])


def _extract_subject_id(path: str) -> int:
    base = os.path.basename(path)
    # eeg_data_augment_{id}.npy
    parts = base.replace(".npy", "").split("_")
    sid = int(parts[-1])
    return sid


def load_dmer_all(
    data_dir: str,
    eeg_glob: str = "eeg_data_augment_*.npy",
    label_glob: str = "label_augment_*.npy",
    eps: float = 1e-8,
) -> Tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    """
    One-time load all subjects into RAM.
    - EEG input file shape: (18, 4, 779, 300)
    - Label file shape: (779, 10)
    Returns:
      data: (N, 18, 1200) float32 tensor
      labels: (N, 10) float32 tensor (distributions)
      subject_ids: (N,) int64 numpy array
    """
    eeg_files = sorted(glob(os.path.join(data_dir, eeg_glob)))
    label_files = sorted(glob(os.path.join(data_dir, label_glob)))
    if not eeg_files:
        raise FileNotFoundError(f"No EEG files matched {os.path.join(data_dir, eeg_glob)}")
    if not label_files:
        raise FileNotFoundError(f"No label files matched {os.path.join(data_dir, label_glob)}")

    label_map: Dict[int, str] = {_extract_subject_id(p): p for p in label_files}
    data_list: List[np.ndarray] = []
    label_list: List[np.ndarray] = []
    sid_list: List[np.ndarray] = []

    for eeg_path in eeg_files:
        sid = _extract_subject_id(eeg_path)
        if sid not in label_map:
            raise FileNotFoundError(f"Missing label for subject {sid}: expected label_augment_{sid}.npy")
        y_path = label_map[sid]
        x = np.load(eeg_path)  # (18, 4, 779, 300)
        y = np.load(y_path)    # (779, 10)

        if x.shape != (INPUT_CHANNELS_RAW, 4, y.shape[0], 300):
            raise ValueError(f"Unexpected EEG shape for {eeg_path}: got {x.shape}, label {y.shape}")
        if y.shape[1] != NUM_CLASSES:
            raise ValueError(f"Unexpected label shape for {y_path}: got {y.shape}")

        # (18, 4, 779, 300) -> (779, 18, 4, 300) -> (779, 18, 1200)
        x = np.transpose(x, (2, 0, 1, 3)).astype(np.float32, copy=False)
        x = x.reshape(x.shape[0], x.shape[1], x.shape[2] * x.shape[3]).astype(np.float32, copy=False)

        # ensure distribution label is valid
        y = y.astype(np.float32, copy=False)
        y = np.clip(y, 0.0, None)
        y_sum = y.sum(axis=1, keepdims=True)
        y_sum = np.where(y_sum < eps, 1.0, y_sum)
        y = y / y_sum

        data_list.append(x)
        label_list.append(y)
        sid_list.append(np.full((x.shape[0],), sid, dtype=np.int64))

    data_all = np.concatenate(data_list, axis=0)
    labels_all = np.concatenate(label_list, axis=0)
    subject_ids = np.concatenate(sid_list, axis=0)

    # Dataset-level Z-score: one global mean/std over entire dataset to preserve relative energy across samples
    global_mean = float(data_all.mean())
    global_std = float(data_all.std())
    if global_std < eps:
        global_std = eps
    data_all = ((data_all - global_mean) / global_std).astype(np.float32, copy=False)
    return torch.from_numpy(data_all), torch.from_numpy(labels_all), subject_ids


def subject_wise_split(subject_ids: np.ndarray, n_train=43, n_val=9, n_test=9, seed=42):
    subject_ids = np.asarray(subject_ids, dtype=np.int64)
    unique_subjects = np.unique(subject_ids)
    if n_train + n_val + n_test != len(unique_subjects):
        raise ValueError(
            f"Split sizes must sum to #subjects. Got {n_train+n_val+n_test} vs {len(unique_subjects)}"
        )
    rng = np.random.default_rng(seed)
    perm = rng.permutation(unique_subjects)
    train_subs = perm[:n_train]
    val_subs = perm[n_train : n_train + n_val]
    test_subs = perm[n_train + n_val :]
    train_idx = np.where(np.isin(subject_ids, train_subs))[0]
    val_idx = np.where(np.isin(subject_ids, val_subs))[0]
    test_idx = np.where(np.isin(subject_ids, test_subs))[0]
    return train_idx, val_idx, test_idx, train_subs, val_subs, test_subs


# ---------------------------------------------------------------------------
# 分布指标计算 (与 finetune_EEGPT_DMER.py 的 compute_distribution_metrics 对齐)
# ---------------------------------------------------------------------------
# Clark: 采用 finetune 公式 Clark = sqrt( sum_i (p_i - q_i)^2 / (p_i + q_i + 1e-10) )，
#        分母为 (p+q+eps)，当 p,q 都接近 0 时分子 (p-q)^2 也小，不易爆炸。
# 预处理: pred/true 仅 clip(0, None) 后 L1 归一化，与 finetune 一致。
# ---------------------------------------------------------------------------
METRICS_EPS = 1e-10             # Clark/Canberra 分母加项，与 finetune_EEGPT_DMER 一致
METRICS_SQUEEZE_THRESH = 0.0    # 不再做阈值挤压，与 finetune 一致（仅 clip + 归一化）


def _squeeze_and_renorm(dist: torch.Tensor, thresh: float = 0.0, eps: float = METRICS_EPS) -> torch.Tensor:
    """Clip to >=0, optionally zero out values < thresh, then L1-normalize (align with finetune preprocessing)."""
    out = dist.clone().clamp(min=0.0)
    if thresh > 0:
        out[out < thresh] = 0.0
    s = out.sum(dim=-1, keepdim=True).clamp_min(eps)
    out = out / s
    return out


def _logits_to_stable_prob(logits: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Convert logits to probability; clamp and renormalize for stable Clark/Canberra/KL."""
    p = F.softmax(logits, dim=-1).clamp(min=eps)
    p = p / p.sum(dim=-1, keepdim=True).clamp_min(eps)
    return p


@torch.no_grad()
def compute_distribution_metrics(logits: torch.Tensor, target: torch.Tensor, eps: float = METRICS_EPS) -> Dict[str, float]:
    """
    logits: (N, 10); target: (N, 10). 与 finetune_EEGPT_DMER.compute_distribution_metrics 对齐。
    Clark = sqrt( sum_i (p_i - q_i)^2 / (p_i + q_i + 1e-10) )，与 finetune 一致。
    """
    p = F.softmax(logits, dim=-1).clamp(min=0.0)
    p = p / (p.sum(dim=-1, keepdim=True).clamp_min(eps))
    q = target.clamp(min=0.0)
    q = q / (q.sum(dim=-1, keepdim=True).clamp_min(eps))
    diff = (p - q).abs()

    chebyshev = diff.max(dim=1).values

    # Clark: 与 finetune_EEGPT_DMER 一致，sqrt(sum((p-q)^2 / (p+q+1e-10)))
    denom_clark = (p + q + eps)
    clark = torch.sqrt(torch.sum(((p - q) ** 2) / denom_clark, dim=1))

    # Canberra: 与 finetune 一致，sum(|p-q| / (|p|+|q|+eps))
    canberra_denom = (p.abs() + q.abs() + eps)
    canberra = torch.sum(diff / canberra_denom, dim=1)

    log_p = torch.log(p.clamp_min(eps))
    log_q = torch.log(q.clamp_min(eps))
    kl = torch.sum(q * (log_q - log_p), dim=1)

    norm_p = torch.norm(p, dim=1).clamp_min(eps)
    norm_q = torch.norm(q, dim=1).clamp_min(eps)
    cosine = torch.sum(p * q, dim=1) / (norm_p * norm_q)

    intersection = torch.sum(torch.minimum(p, q), dim=1)

    return {
        "Chebyshev": chebyshev.mean().item(),
        "Clark": clark.mean().item(),
        "Canberra": canberra.mean().item(),
        "KL": kl.mean().item(),
        "Cosine": cosine.mean().item(),
        "Intersection": intersection.mean().item(),
    }


def _augment_noise(x: torch.Tensor, noise_std: float = 0.01) -> torch.Tensor:
    if noise_std <= 0:
        return x
    return x + torch.randn_like(x, device=x.device) * noise_std


def train_one_epoch(model, loader, optimizer, criterion, device, noise_std: float = 0.01) -> float:
    model.train()
    total, n = 0.0, 0
    for x, y, _sid in loader:
        x = x.to(device, non_blocking=True).float()
        y = y.to(device, non_blocking=True).float()
        x = _augment_noise(x, noise_std=noise_std)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total += loss.item()
        n += 1
    return total / max(n, 1)


@torch.no_grad()
def eval_loss_and_collect(model, loader, criterion, device):
    model.eval()
    total, n = 0.0, 0
    preds = []
    targets = []
    for x, y, _sid in loader:
        x = x.to(device).float()
        y = y.to(device).float()
        logits = model(x)
        loss = criterion(logits, y)
        total += loss.item()
        n += 1
        preds.append(logits.detach().cpu())
        targets.append(y.detach().cpu())
    pred_all = torch.cat(preds, dim=0) if preds else torch.empty((0, NUM_CLASSES))
    target_all = torch.cat(targets, dim=0) if targets else torch.empty((0, NUM_CLASSES))
    return total / max(n, 1), pred_all, target_all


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


def main():
    parser = argparse.ArgumentParser(description="Linear Probing on DMER (frozen EEGDM encoder + distribution head)")
    parser.add_argument("--ckpt", type=str, default="", help="Path to EEGDM checkpoint (.pt). Default: search current script dir.")
    parser.add_argument("--data_dir", type=str, default="/data3/liutong/data/DMER", help="Directory containing eeg_data_augment_*.npy and label_augment_*.npy")
    parser.add_argument("--results_dir", type=str, default=os.path.join(REPO_ROOT, "results", "linear_probing_dmer"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_epochs", type=int, default=10)
    parser.add_argument("--augment_noise_std", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_runs", type=int, default=3)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--pin_data_to_gpu", action="store_true", help="Pin full dataset to GPU (num_workers will be forced to 0).")
    parser.add_argument("--eps", type=float, default=1e-8)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    os.makedirs(args.results_dir, exist_ok=True)
    exp_index = len(glob(os.path.join(args.results_dir, "*")))
    exp_dir = os.path.join(args.results_dir, f"{exp_index:03d}-DMER_LinearProbing")
    os.makedirs(exp_dir, exist_ok=True)
    logger = create_logger(exp_dir)

    logger.info("=" * 70)
    logger.info("Linear Probing on DMER (distribution prediction, 10-dim)")
    logger.info("Protocol: 43:9:9, 3 runs, {} epochs, 0.7*KL+0.3*MSE, T=0.8, Clark=finetune_EEGPT_DMER formula, dataset-level Z-score.".format(args.epochs))
    logger.info("Data: one-time load; reshape (18,4,779,300)->(779,18,1200); global (dataset-level) Z-score.")
    logger.info("=" * 70)

    logger.info(f"Loading DMER from {args.data_dir} (one-time load into RAM) ...")
    all_data, all_labels, all_subject_ids = load_dmer_all(args.data_dir, eps=args.eps)
    n_samples = all_data.shape[0]
    n_subjects = len(np.unique(all_subject_ids))
    logger.info(f"Total samples: {n_samples}, subjects: {n_subjects}, data tensor: {tuple(all_data.shape)}")

    ckpt_path = resolve_ckpt_path(args.ckpt, search_dirs=(THIS_DIR, REPO_ROOT))
    logger.info(f"Loading pretrained EEGDM encoder from: {ckpt_path}")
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
    dataset = DMERDataset(all_data, all_labels, all_subject_ids, device=pin_device)

    def _collate(batch):
        x = torch.stack([b[0] for b in batch])
        y = torch.stack([b[1] for b in batch])
        sids = [b[2] for b in batch]
        return x, y, sids

    run_metrics: Dict[str, List[float]] = {k: [] for k in ["Chebyshev", "Clark", "Canberra", "KL", "Cosine", "Intersection"]}
    seeds = [args.seed + r for r in range(args.n_runs)]

    for run_i, run_seed in enumerate(seeds, start=1):
        set_seed(run_seed)
        train_idx, val_idx, test_idx, train_s, val_s, test_s = subject_wise_split(
            all_subject_ids, n_train=43, n_val=9, n_test=9, seed=run_seed
        )
        logger.info("")
        logger.info(f"Run {run_i} | Seed {run_seed}")
        logger.info(f"  Train subjects ({len(train_s)}): {train_s.tolist()}")
        logger.info(f"  Val   subjects ({len(val_s)}): {val_s.tolist()}")
        logger.info(f"  Test  subjects ({len(test_s)}): {test_s.tolist()}")
        logger.info(f"  Samples | Train {len(train_idx)} | Val {len(val_idx)} | Test {len(test_idx)}")

        train_set = Subset(dataset, train_idx)
        val_set = Subset(dataset, val_idx)
        test_set = Subset(dataset, test_idx)

        train_loader = DataLoader(
            train_set,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=(torch.cuda.is_available() and pin_device is None),
            collate_fn=_collate,
        )
        val_loader = DataLoader(
            val_set,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=_collate,
        )
        test_loader = DataLoader(
            test_set,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=_collate,
        )

        model = EEGDistributionHead(
            vit_encoder=vit_encoder,
            input_size=INPUT_TIME_LEN,
            in_channels_raw=INPUT_CHANNELS_RAW,
            segment_size=PATCH_SIZE,
            num_classes=NUM_CLASSES,
            dropout=0.3,
        ).to(device)

        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logger.info(f"  Model params | Total: {total_params:,} | Trainable: {trainable_params:,}")

        criterion = KLPlusMSELoss(kl_weight=0.7, mse_weight=0.3)
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=3, min_lr=1e-6
        )

        best_val = float("inf")
        best_state = None
        for epoch in range(1, args.epochs + 1):
            if epoch <= args.warmup_epochs:
                warmup_scale = epoch / args.warmup_epochs
                for g in optimizer.param_groups:
                    g["lr"] = args.lr * warmup_scale
            train_loss = train_one_epoch(
                model, train_loader, optimizer, criterion, device, noise_std=args.augment_noise_std
            )
            val_loss, _vp, _vt = eval_loss_and_collect(model, val_loader, criterion, device)
            if epoch > args.warmup_epochs:
                scheduler.step(val_loss)
            logger.info(
                f"  Run {run_i} | Epoch {epoch:03d}/{args.epochs} | Train KL: {train_loss:.6f} | Val KL: {val_loss:.6f}"
            )
            if val_loss < best_val:
                best_val = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if best_state is not None:
            model.load_state_dict(best_state, strict=True)

        test_loss, pred_all, target_all = eval_loss_and_collect(model, test_loader, criterion, device)
        metrics = compute_distribution_metrics(pred_all, target_all, eps=METRICS_EPS)
        logger.info(f"  Run {run_i} | Test KL (loss): {test_loss:.6f}")
        logger.info(
            "  Run {} | Metrics | Chebyshev={:.6f} | Clark={:.6f} | Canberra={:.6f} | KL={:.6f} | Cosine={:.6f} | Intersection={:.6f}".format(
                run_i,
                metrics["Chebyshev"],
                metrics["Clark"],
                metrics["Canberra"],
                metrics["KL"],
                metrics["Cosine"],
                metrics["Intersection"],
            )
        )
        for k in run_metrics:
            run_metrics[k].append(metrics[k])

        del model
        torch.cuda.empty_cache()

    logger.info("")
    logger.info("=" * 70)
    logger.info(f"DMER Linear Probing Results (mean ± std over {args.n_runs} runs)")
    logger.info("=" * 70)
    summary_lines = []
    for k in ["Chebyshev", "Clark", "Canberra", "KL", "Cosine", "Intersection"]:
        vals = np.array(run_metrics[k], dtype=np.float64)
        mean = float(vals.mean())
        std = float(vals.std())
        arrow = "↓" if k in ("Chebyshev", "Clark", "Canberra", "KL") else "↑"
        line = f"{k}({arrow}): {mean:.6f} ± {std:.6f}"
        logger.info(line)
        summary_lines.append(line)
    logger.info("=" * 70)

    results_path = os.path.join(exp_dir, "results.txt")
    with open(results_path, "w", encoding="utf-8") as f:
        f.write("Linear Probing DMER (distribution prediction)\n")
        f.write("Protocol: 43:9:9, 3 runs, {} epochs, 0.7*KL+0.3*MSE, T=0.8, Clark=finetune_EEGPT_DMER formula, ReduceLROnPlateau patience=3.\n".format(args.epochs))
        f.write("=" * 70 + "\n")
        for r in range(args.n_runs):
            f.write(
                "Run {}: Chebyshev={:.6f}, Clark={:.6f}, Canberra={:.6f}, KL={:.6f}, Cosine={:.6f}, Intersection={:.6f}\n".format(
                    r + 1,
                    run_metrics["Chebyshev"][r],
                    run_metrics["Clark"][r],
                    run_metrics["Canberra"][r],
                    run_metrics["KL"][r],
                    run_metrics["Cosine"][r],
                    run_metrics["Intersection"][r],
                )
            )
        f.write("=" * 70 + "\n")
        for line in summary_lines:
            f.write(line + "\n")
    logger.info(f"Results saved to {results_path}")

    print("\n" + "=" * 70)
    print("DMER Linear Probing – Final Results (mean ± standard deviation)")
    print("=" * 70)
    for line in summary_lines:
        print(line)
    print("=" * 70)


if __name__ == "__main__":
    main()

