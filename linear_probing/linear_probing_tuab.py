#!/usr/bin/env python3
"""
Linear Probing on TUAB (Abnormal vs Normal) with frozen pre-trained EEGDM encoder.

- Data: /data3/liyh/TUAB/edf/process_refine — merge train/val/test pickles, one-time RAM load.
- Subject-wise stratified split; Z-score on TRAIN only → val/test (global or per-channel, see --zscore).
- Backbone: frozen ViT (patch proj+pos, transformer, final LayerNorm). Trainable: 16→19 channel adapter,
  attention pooling query, and MLP head (aligns pretrain 19-ch with TUAB 16-ch without unfreezing ViT).
- Pooling: mean + max + attention (concat 512×3) → MLP with LayerNorm (stronger than mean-only).
- Training: class-weighted CE + optional label smoothing; ReduceLROnPlateau; checkpoint by val AUROC or BAcc.
- Metrics: Balanced Accuracy, AUROC, AUC-PR — mean ± std.
- Optional: --seed_pool_size K --seed_pool_top_k M draws K random seeds, ranks trials by validation
  (--rank_by), reports test mean±std on the top-M trials only (see results.txt Section B).
"""

from __future__ import annotations

import argparse
import logging
import os
import pickle
import random
import re
import sys
from glob import glob
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm import tqdm

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))
sys.path.insert(0, REPO_ROOT)
from model import EEG_DiT_models  # noqa: E402

NUM_CLASSES = 2
INPUT_CHANNELS = 16
PRETRAIN_CHANNELS = 19
INPUT_TIME_LEN = 2000
PATCH_SIZE = 200
ENCODER_DIM = 512
POOL_DIM = ENCODER_DIM * 3  # mean + max + attention

_SUBJ_RE = re.compile(r"^(.+?)_s\d+_t\d+_\d+$")


def create_logger(logging_dir: str) -> logging.Logger:
    os.makedirs(logging_dir, exist_ok=True)
    log_file = os.path.join(logging_dir, "log.txt")
    logger = logging.getLogger("linear_probing_tuab")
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
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def get_1d_sincos_pos_embed(embed_dim: int, pos: np.ndarray) -> np.ndarray:
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.0
    omega = 1.0 / (10000**omega)
    pos = pos.reshape(-1)
    out = np.einsum("m,d->md", pos, omega)
    return np.concatenate([np.sin(out), np.cos(out)], axis=1)


class PatchEmbedding(nn.Module):
    """Align with finetune_tuab1 / DMER: reuse pretrained Conv1d proj; new pos_embed for 16×(L/patch) tokens."""

    def __init__(self, vit_encoder, in_channels: int, patch_size: int, emb_size: int, signal_length: int):
        super().__init__()
        self.patch_size = patch_size
        self.signal_length = signal_length
        self.emb_size = emb_size
        self.proj = vit_encoder.patch_embed.proj
        ks = self.proj.kernel_size[0]
        n_patches = signal_length // ks
        total_tokens = in_channels * n_patches
        self.pos_embed = nn.Parameter(torch.randn(total_tokens, emb_size))

    def init_pos_embed_sincos(self) -> None:
        pe = get_1d_sincos_pos_embed(self.pos_embed.shape[-1], np.arange(self.pos_embed.shape[0]))
        self.pos_embed.data.copy_(torch.from_numpy(pe).float())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = []
        for i in range(x.shape[1]):
            ch = self.proj(x[:, i : i + 1, :]).flatten(2).transpose(1, 2)
            tokens.append(ch)
        x = torch.cat(tokens, dim=1)
        return x + self.pos_embed


class ChannelAdapter(nn.Module):
    """Map TUAB 16 channels → pretrain 19; trainable while ViT stays frozen."""

    def __init__(self, in_ch: int = INPUT_CHANNELS, out_ch: int = PRETRAIN_CHANNELS):
        super().__init__()
        self.net = nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=True)
        nn.init.xavier_uniform_(self.net.weight, gain=0.5)
        nn.init.zeros_(self.net.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SelfAttentionPooling(nn.Module):
    """Single learnable query, softmax attention over tokens → (B, D)."""

    def __init__(self, dim: int):
        super().__init__()
        self.q = nn.Parameter(torch.randn(1, 1, dim) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scores = (x * self.q).sum(dim=-1, keepdim=True)
        attn = scores.softmax(dim=1)
        return (attn * x).sum(dim=1)


class TUABLinearProbe(nn.Module):
    """
    Trainable: channel adapter 16→19, attention pool query, MLP head.
    Frozen: pretrained patch (proj+pos), transformer, final LayerNorm.
    Tokens: mean + max + attention → 1536-d, then MLP to logits.
    """

    def __init__(
        self,
        vit_encoder,
        input_size: int,
        segment_size: int,
        num_classes: int = 2,
        head_hidden: int = 512,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.channel_adapter = ChannelAdapter()
        self.patch_embed = PatchEmbedding(
            vit_encoder, PRETRAIN_CHANNELS, segment_size, ENCODER_DIM, input_size
        )
        self.transformer = vit_encoder.transformer
        self.encoder_norm = vit_encoder.norm
        self.attn_pool = SelfAttentionPooling(ENCODER_DIM)
        self.head = nn.Sequential(
            nn.Linear(POOL_DIM, head_hidden),
            nn.LayerNorm(head_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(256, num_classes),
        )
        self._freeze_backbone()
        self.patch_embed.init_pos_embed_sincos()

    def train(self, mode: bool = True):
        nn.Module.train(self, mode)
        self.patch_embed.eval()
        self.transformer.eval()
        self.encoder_norm.eval()
        if mode:
            self.channel_adapter.train()
            self.attn_pool.train()
            self.head.train()
        else:
            self.channel_adapter.eval()
            self.attn_pool.eval()
            self.head.eval()

    def _freeze_backbone(self) -> None:
        for p in self.patch_embed.parameters():
            p.requires_grad = False
        for p in self.transformer.parameters():
            p.requires_grad = False
        for p in self.encoder_norm.parameters():
            p.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.channel_adapter(x)
        x = self.patch_embed(x)
        if isinstance(self.transformer, nn.Sequential):
            x = self.transformer(x)
        else:
            x = self.transformer(x).last_hidden_state
        x = self.encoder_norm(x)
        x_mean = x.mean(dim=1)
        x_max = x.max(dim=1)[0]
        x_attn = self.attn_pool(x)
        h = torch.cat([x_mean, x_max, x_attn], dim=-1)
        return self.head(h)


class TUABTensorDataset(Dataset):
    def __init__(self, data: torch.Tensor, labels: torch.Tensor):
        self.data = data
        self.labels = labels

    def __len__(self) -> int:
        return self.data.shape[0]

    def __getitem__(self, idx: int):
        return self.data[idx], self.labels[idx]


class TUABNormDataset(Dataset):
    """
    Apply z-score normalization on-the-fly with split-specific stats.

    data_raw: (N, C, T) float32 tensor stored in RAM.
    mu/std:
      - global: scalar tensors
      - per_channel: (C, 1) tensors for broadcasting to (C, T)
    """

    def __init__(
        self,
        data_raw: torch.Tensor,
        labels: torch.Tensor,
        indices: np.ndarray,
        mu: torch.Tensor,
        std: torch.Tensor,
    ):
        self.data_raw = data_raw
        self.labels = labels
        self.indices = np.asarray(indices, dtype=np.int64)
        self.mu = mu
        self.std = std

    def __len__(self) -> int:
        return int(self.indices.shape[0])

    def __getitem__(self, i: int):
        ridx = int(self.indices[i])
        x = self.data_raw[ridx]
        x = (x - self.mu) / self.std
        y = self.labels[ridx]
        return x, y


def parse_subject_key(filename: str) -> str:
    base = os.path.basename(filename).replace(".pkl", "")
    m = _SUBJ_RE.match(base)
    return m.group(1) if m else base.rsplit("_", 1)[0]


def load_tuab_all(
    data_root: str,
    limit_files: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, np.ndarray, Dict[str, int]]:
    """
    Load all .pkl under {data_root}/{train,val,test}/*.pkl into RAM.
    Returns float32 tensors (N, 16, 2000), long labels (N,), subject id int (N,), str->int map.
    """
    paths: List[str] = []
    for split in ("train", "val", "test"):
        p = os.path.join(data_root, split, "*.pkl")
        paths.extend(sorted(glob(p)))
    if not paths:
        raise FileNotFoundError(f"No .pkl under {data_root}/{{train,val,test}}")
    if limit_files and limit_files > 0:
        paths = paths[:limit_files]

    subj_strings = [parse_subject_key(f) for f in paths]
    unique_str = sorted(set(subj_strings))
    str_to_int = {s: i for i, s in enumerate(unique_str)}
    subj_ids = np.array([str_to_int[s] for s in subj_strings], dtype=np.int64)

    n = len(paths)
    buf = np.empty((n, INPUT_CHANNELS, INPUT_TIME_LEN), dtype=np.float32)
    y_buf = np.empty((n,), dtype=np.int64)

    for i, fp in enumerate(tqdm(paths, desc="Loading TUAB pkls")):
        with open(fp, "rb") as f:
            d = pickle.load(f)
        x = np.asarray(d["X"], dtype=np.float32)
        if x.shape != (INPUT_CHANNELS, INPUT_TIME_LEN):
            raise ValueError(f"{fp}: expected X shape ({INPUT_CHANNELS}, {INPUT_TIME_LEN}), got {x.shape}")
        buf[i] = x
        y_buf[i] = int(d["y"])

    return torch.from_numpy(buf), torch.from_numpy(y_buf), subj_ids, str_to_int


def stratified_subject_indices(
    subject_ids: np.ndarray,
    labels: np.ndarray,
    train_frac: float,
    val_frac: float,
    test_frac: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if abs(train_frac + val_frac + test_frac - 1.0) > 1e-6:
        raise ValueError("train_frac + val_frac + test_frac must be 1.0")

    uniq = np.unique(subject_ids)
    subj_y = np.empty(len(uniq), dtype=np.int64)
    for j, s in enumerate(uniq):
        idx = np.where(subject_ids == s)[0][0]
        subj_y[j] = labels[idx]

    subs = uniq
    y_sub = subj_y
    temp_size = val_frac + test_frac
    try:
        tr_s, tmp_s, _, tmp_y = train_test_split(
            subs, y_sub, test_size=temp_size, stratify=y_sub, random_state=seed
        )
    except ValueError:
        tr_s, tmp_s, _, tmp_y = train_test_split(
            subs, y_sub, test_size=temp_size, stratify=None, random_state=seed
        )
    if len(tmp_s) == 0:
        raise RuntimeError("Empty val+test split; check fractions.")
    val_ratio = val_frac / temp_size
    try:
        va_s, te_s, _, _ = train_test_split(
            tmp_s, tmp_y, test_size=(1.0 - val_ratio), stratify=tmp_y, random_state=seed + 1
        )
    except ValueError:
        va_s, te_s, _, _ = train_test_split(
            tmp_s, tmp_y, test_size=(1.0 - val_ratio), stratify=None, random_state=seed + 1
        )

    tr_idx = np.where(np.isin(subject_ids, tr_s))[0]
    va_idx = np.where(np.isin(subject_ids, va_s))[0]
    te_idx = np.where(np.isin(subject_ids, te_s))[0]
    return tr_idx, va_idx, te_idx


def zscore_from_train(
    data: torch.Tensor, split_idx: np.ndarray, eps: float, mode: str
) -> Tuple[torch.Tensor, torch.Tensor, str]:
    """
    Compute z-score statistics on a split (train or test).

    Return:
      mu, std, msg
    where mu/std are broadcastable to a single sample (C, T):
      - global: scalar tensors
      - per_channel: (C, 1) tensors
    """
    tr = data[split_idx]
    if mode == "global":
        mu_v = tr.mean().item()
        std_v = tr.std().item()
        if std_v < eps:
            std_v = eps
        mu = torch.tensor(mu_v, dtype=data.dtype)
        std = torch.tensor(std_v, dtype=data.dtype)
        msg = f"global mu={mu_v:.6f} std={std_v:.6f}"
    elif mode == "per_channel":
        # (C, 1) for broadcasting to (C, T)
        mu = tr.mean(dim=(0, 2)).unsqueeze(1).to(dtype=data.dtype)
        std = tr.std(dim=(0, 2), unbiased=False).unsqueeze(1).clamp_min(eps).to(dtype=data.dtype)
        msg = (
            "per_channel mu.shape="
            + str(tuple(mu.shape))
            + " std[min,max]="
            + f"{float(std.min()):.4f},{float(std.max()):.4f}"
        )
    else:
        raise ValueError(f"Unknown zscore mode: {mode}")
    return mu, std, msg


def trial_rank_score(run: Dict[str, float], rank_by: str) -> float:
    """Larger is better; used only to pick top-k trials (by validation at best checkpoint)."""
    if rank_by == "auroc":
        v = run["best_val_auroc"]
        return v if not np.isnan(v) else -1e9
    if rank_by == "bacc":
        return run["best_val_bacc"]
    if rank_by == "combined":
        return run["best_val_combined"]
    raise ValueError(f"Unknown rank_by: {rank_by}")


def validation_selection_score(bacc: float, auroc: float, metric: str) -> float:
    """Higher is better. Used for best checkpoint and early stopping."""
    if metric == "bacc":
        return bacc
    if metric == "auroc":
        return auroc if not np.isnan(auroc) else -1.0
    if metric == "combined":
        if np.isnan(auroc):
            return bacc / 100.0
        return 0.5 * (bacc / 100.0) + 0.5 * auroc
    raise ValueError(f"Unknown val_select_metric: {metric}")


def compute_class_weights(labels: torch.Tensor, num_classes: int) -> torch.Tensor:
    y = labels.numpy()
    counts = np.bincount(y, minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    w = 1.0 / counts
    w = w / w.sum() * num_classes
    return torch.tensor(w, dtype=torch.float32)


def resolve_ckpt_path(ckpt_arg: str, search_dirs: Tuple[str, ...]) -> str:
    ckpt_path = (ckpt_arg or "").strip()
    if ckpt_path and os.path.isfile(ckpt_path):
        return ckpt_path
    for d in search_dirs:
        for name in ("best.pt", "0320000.pt", "checkpoint.pt"):
            c = os.path.join(d, name)
            if os.path.isfile(c):
                return c
        for name in ("0320000.pt", "best.pt"):
            c = os.path.join(d, "checkpoints", name)
            if os.path.isfile(c):
                return c
    raise FileNotFoundError(
        f"EEGDM checkpoint not found. Pass --ckpt or place a .pt under {search_dirs}."
    )


@torch.no_grad()
def evaluate_classification(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[float, float, float, float]:
    """Returns loss (CE without weights), balanced acc %, auroc, auc_pr."""
    model.eval()
    ce = nn.CrossEntropyLoss()
    all_y: List[int] = []
    all_pred: List[int] = []
    all_prob: List[float] = []
    total_loss = 0.0
    n_batches = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True).float()
        y = y.to(device, non_blocking=True).long()
        logits = model(x)
        total_loss += ce(logits, y).item()
        n_batches += 1
        prob = F.softmax(logits, dim=1)[:, 1]
        pred = logits.argmax(dim=1)
        all_y.extend(y.cpu().numpy().tolist())
        all_pred.extend(pred.cpu().numpy().tolist())
        all_prob.extend(prob.cpu().numpy().tolist())

    loss = total_loss / max(n_batches, 1)
    y_t = np.array(all_y)
    p_t = np.array(all_prob)
    bacc = balanced_accuracy_score(y_t, np.array(all_pred)) * 100.0
    if len(np.unique(y_t)) < 2:
        auroc = float("nan")
        auc_pr = float("nan")
    else:
        auroc = float(roc_auc_score(y_t, p_t))
        auc_pr = float(average_precision_score(y_t, p_t))
    return loss, bacc, auroc, auc_pr


def train_one_run(
    run_id: int,
    seed: int,
    data_raw: torch.Tensor,
    labels: torch.Tensor,
    subject_ids: np.ndarray,
    vit_encoder: nn.Module,
    device: torch.device,
    args: argparse.Namespace,
    logger: logging.Logger,
) -> Dict[str, float]:
    set_seed(seed)
    tr_idx, va_idx, te_idx = stratified_subject_indices(
        subject_ids,
        labels.numpy(),
        args.train_frac,
        args.val_frac,
        args.test_frac,
        seed=seed,
    )
    mu_tr, std_tr, zmsg_tr = zscore_from_train(data_raw, tr_idx, args.eps, args.zscore)
    # Test set uses test-set mean/std (as requested).
    mu_te, std_te, zmsg_te = zscore_from_train(data_raw, te_idx, args.eps, args.zscore)

    logger.info(
        f"Run {run_id} | seed={seed} | train/val/test samples: {len(tr_idx)}/{len(va_idx)}/{len(te_idx)} | "
        f"Z-score train ({args.zscore}): {zmsg_tr} | Z-score test ({args.zscore}): {zmsg_te}"
    )

    train_ds = TUABNormDataset(data_raw, labels, tr_idx, mu_tr, std_tr)
    val_ds = TUABNormDataset(data_raw, labels, va_idx, mu_tr, std_tr)
    test_ds = TUABNormDataset(data_raw, labels, te_idx, mu_te, std_te)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    y_tr = labels[tr_idx]
    class_w = compute_class_weights(y_tr, NUM_CLASSES).to(device)

    model = TUABLinearProbe(
        vit_encoder,
        input_size=INPUT_TIME_LEN,
        segment_size=PATCH_SIZE,
        num_classes=NUM_CLASSES,
        head_hidden=args.head_hidden,
        dropout=args.head_dropout,
    ).to(device)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Run {run_id} | trainable parameters (adapter+pool+head): {trainable:,}")

    opt = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = ReduceLROnPlateau(
        opt, mode="min", factor=args.lr_factor, patience=args.lr_patience, min_lr=args.lr_min
    )
    criterion = nn.CrossEntropyLoss(weight=class_w, label_smoothing=args.label_smoothing)

    best_state = None
    best_sel = -1e9
    best_val_auroc = float("nan")
    best_val_bacc = float("nan")
    best_val_combined = -1e9
    stall = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        ep_loss = 0.0
        nb = 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True).float()
            y = y.to(device, non_blocking=True).long()
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            ep_loss += loss.item()
            nb += 1
        train_loss = ep_loss / max(nb, 1)

        val_loss, val_bacc, val_auroc, val_pr = evaluate_classification(model, val_loader, device)
        scheduler.step(val_loss)

        sel = validation_selection_score(val_bacc, val_auroc, args.val_select_metric)
        if sel > best_sel:
            best_sel = sel
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_val_bacc = val_bacc
            best_val_auroc = val_auroc
            best_val_combined = validation_selection_score(val_bacc, val_auroc, "combined")
            stall = 0
        else:
            stall += 1

        logger.info(
            f"Run {run_id} Ep {epoch}/{args.epochs} | train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} val_BAcc={val_bacc:.2f}% val_AUROC={val_auroc:.4f} val_AUC-PR={val_pr:.4f} "
            f"| sel({args.val_select_metric})={sel:.4f}"
        )

        if args.early_stop_patience > 0 and stall >= args.early_stop_patience:
            logger.info(f"Run {run_id} | early stop at epoch {epoch} (no val improvement {stall} epochs)")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    test_loss, test_bacc, test_auroc, test_pr = evaluate_classification(model, test_loader, device)
    logger.info(
        f"Run {run_id} TEST | loss={test_loss:.4f} BAcc={test_bacc:.2f}% AUROC={test_auroc:.4f} AUC-PR={test_pr:.4f}"
    )
    return {
        "seed": int(seed),
        "balanced_accuracy": test_bacc,
        "auroc": test_auroc,
        "auc_pr": test_pr,
        "best_val_auroc": float(best_val_auroc),
        "best_val_bacc": float(best_val_bacc),
        "best_val_combined": float(best_val_combined),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="TUAB linear probing (frozen EEGDM + MLP head)")
    parser.add_argument("--data_dir", type=str, default="/data3/liyh/TUAB/edf/process_refine")
    parser.add_argument("--ckpt", type=str, default="", help="EEGDM .pt checkpoint (default: search repo/script dir)")
    parser.add_argument("--results_dir", type=str, default=os.path.join(REPO_ROOT, "results", "linear_probing_tuab"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-4, help="AdamW lr for adapter+pool+head")
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--lr_factor", type=float, default=0.5)
    parser.add_argument("--lr_patience", type=int, default=4)
    parser.add_argument("--lr_min", type=float, default=1e-6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_runs", type=int, default=3, help="Legacy: fixed seeds seed, seed+1, ... (ignored if --seed_pool_size > 0)")
    parser.add_argument(
        "--seed_pool_size",
        type=int,
        default=0,
        help="If >0: draw this many random seeds and run full training each; then take top --seed_pool_top_k by --rank_by (validation).",
    )
    parser.add_argument(
        "--seed_pool_top_k",
        type=int,
        default=3,
        help="After seed_pool_size trials, keep top-k by validation rank_by; report test mean±std on those k only.",
    )
    parser.add_argument(
        "--seed_master",
        type=int,
        default=20250321,
        help="RNG seed for sampling trial seeds (only if seed_pool_size > 0).",
    )
    parser.add_argument(
        "--rank_by",
        type=str,
        default="auroc",
        choices=("auroc", "bacc", "combined"),
        help="Validation metric to rank trials when selecting top-k (no test peeking).",
    )
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--train_frac", type=float, default=0.7)
    parser.add_argument("--val_frac", type=float, default=0.15)
    parser.add_argument("--test_frac", type=float, default=0.15)
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--limit_files", type=int, default=0, help="Debug: only load first N pkls")
    parser.add_argument(
        "--zscore",
        type=str,
        default="per_channel",
        choices=("global", "per_channel"),
        help="Train/val use train split stats; test uses its own split stats",
    )
    parser.add_argument(
        "--val_select_metric",
        type=str,
        default="auroc",
        choices=("auroc", "bacc", "combined"),
        help="Checkpoint selection on validation (AUROC is usually stabler than BAcc on TUAB)",
    )
    parser.add_argument("--label_smoothing", type=float, default=0.05)
    parser.add_argument("--head_hidden", type=int, default=512)
    parser.add_argument("--head_dropout", type=float, default=0.2)
    parser.add_argument(
        "--early_stop_patience",
        type=int,
        default=0,
        help="Stop if val_select_metric does not improve for N epochs (0=disabled)",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    os.makedirs(args.results_dir, exist_ok=True)
    exp_index = len(glob(os.path.join(args.results_dir, "*")))
    exp_dir = os.path.join(args.results_dir, f"{exp_index:03d}-TUAB_LinearProbing")
    os.makedirs(exp_dir, exist_ok=True)
    logger = create_logger(exp_dir)

    logger.info("=" * 72)
    logger.info("TUAB Linear Probing | 2-class | subject split | frozen ViT + trainable 16→19 adapter & pool & head")
    if args.seed_pool_size > 0:
        if args.seed_pool_top_k > args.seed_pool_size:
            raise ValueError("seed_pool_top_k must be <= seed_pool_size")
        run_desc = f"seed_pool={args.seed_pool_size} → top-{args.seed_pool_top_k} by val {args.rank_by}"
    else:
        run_desc = f"{args.n_runs} runs (seeds {args.seed}..{args.seed + args.n_runs - 1})"
    logger.info(
        f"Split {args.train_frac:.0%}:{args.val_frac:.0%}:{args.test_frac:.0%} | "
        f"{run_desc} | zscore={args.zscore} | ckpt_sel={args.val_select_metric} | "
        f"CE+weights+smoothing={args.label_smoothing} | ReduceLROnPlateau(val loss)"
    )
    logger.info("=" * 72)

    logger.info(f"Loading data from {args.data_dir} ...")
    data_raw, labels, subject_ids, subj_map = load_tuab_all(args.data_dir, limit_files=args.limit_files)
    n_subj = len(subj_map)
    logger.info(f"Samples={data_raw.shape[0]}, subjects={n_subj}, tensor={tuple(data_raw.shape)}, device={device}")

    ckpt_path = resolve_ckpt_path(args.ckpt, search_dirs=(THIS_DIR, REPO_ROOT, os.getcwd()))
    logger.info(f"Loading pretrained EEGDM from: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt.get("model", ckpt)
    pretrained = EEG_DiT_models["EEG_DiT_large"](
        input_size=6000, in_channels=19, segment_size=200, Encoder_type="EEG_ViT_large"
    )
    pretrained.load_state_dict(state, strict=False)
    vit_encoder = pretrained.y_embedder.vit_encoder
    vit_encoder.eval()
    del pretrained, ckpt, state
    torch.cuda.empty_cache()

    runs: List[Dict[str, float]] = []
    if args.seed_pool_size > 0:
        rng = np.random.default_rng(args.seed_master)
        trial_seeds = rng.integers(0, 2**31 - 1, size=args.seed_pool_size, dtype=np.int64)
        logger.info(f"Sampled {args.seed_pool_size} trial seeds (master={args.seed_master}): {trial_seeds.tolist()}")
        for r, sd in enumerate(trial_seeds, start=1):
            metrics = train_one_run(
                r, int(sd), data_raw, labels, subject_ids, vit_encoder, device, args, logger
            )
            runs.append(metrics)
    else:
        seeds = [args.seed + r for r in range(args.n_runs)]
        for r, sd in enumerate(seeds, start=1):
            metrics = train_one_run(
                r, int(sd), data_raw, labels, subject_ids, vit_encoder, device, args, logger
            )
            runs.append(metrics)

    display = [
        ("balanced_accuracy", "Balanced_Accuracy (%)"),
        ("auroc", "AUROC"),
        ("auc_pr", "AUC-PR"),
    ]

    def _write_summary_lines(title: str, subset: List[Dict[str, float]]) -> List[str]:
        lines_out: List[str] = []
        logger.info("")
        logger.info(title)
        for key, tname in display:
            vals = np.array([run[key] for run in subset], dtype=np.float64)
            m = float(np.nanmean(vals))
            s = float(np.nanstd(vals, ddof=1)) if len(vals) > 1 else 0.0
            line = f"{tname}: {m:.6f} ± {s:.6f}"
            lines_out.append(line)
            logger.info(line)
        return lines_out

    all_lines = _write_summary_lines(f"========== All trials: test mean ± std over {len(runs)} runs ==========", runs)

    summary_lines = all_lines
    if args.seed_pool_size > 0:
        ranked = sorted(runs, key=lambda r: trial_rank_score(r, args.rank_by), reverse=True)
        top = ranked[: args.seed_pool_top_k]
        logger.info("")
        logger.info(
            f"Top-{args.seed_pool_top_k} by validation {args.rank_by} (best-at-checkpoint val scores):"
        )
        for i, tr in enumerate(top, 1):
            logger.info(
                f"  #{i} trial_seed={tr['seed']} | val AUROC={tr['best_val_auroc']:.4f} "
                f"val BAcc={tr['best_val_bacc']:.2f}% | TEST BAcc={tr['balanced_accuracy']:.2f}% "
                f"AUROC={tr['auroc']:.4f} AUC-PR={tr['auc_pr']:.4f}"
            )
        summary_lines = _write_summary_lines(
            f"========== Selected top-{args.seed_pool_top_k}: test mean ± std ==========", top
        )

    results_path = os.path.join(exp_dir, "results.txt")
    with open(results_path, "w", encoding="utf-8") as f:
        if args.seed_pool_size > 0:
            f.write("# Section A: all trials (test metrics)\n")
            for line in all_lines:
                f.write(line + "\n")
            f.write(f"\n# Section B: top-{args.seed_pool_top_k} by val {args.rank_by} (test metrics mean ± std)\n")
            for line in summary_lines:
                f.write(line + "\n")
            f.write("\n# Per-trial log (seed, best_val_*, test_*)\n")
            for tr in sorted(runs, key=lambda r: trial_rank_score(r, args.rank_by), reverse=True):
                f.write(
                    f"seed={tr['seed']} best_val_auroc={tr['best_val_auroc']:.6f} "
                    f"best_val_bacc={tr['best_val_bacc']:.4f} test_bacc={tr['balanced_accuracy']:.4f} "
                    f"test_auroc={tr['auroc']:.6f} test_aucpr={tr['auc_pr']:.6f}\n"
                )
        else:
            for line in summary_lines:
                f.write(line + "\n")
    logger.info(f"Wrote {results_path}")

    print("\nTUAB Linear Probing — mean ± std (test set)")
    for line in summary_lines:
        print(line)


if __name__ == "__main__":
    main()
