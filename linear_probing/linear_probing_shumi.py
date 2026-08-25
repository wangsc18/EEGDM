#!/usr/bin/env python3
"""
Linear Probing on SHU-MI using pre-trained EEGDM encoder.
- Encoder: frozen; last-4-layer outputs concatenated -> 2048-dim.
- Head: LayerNorm(2048) -> Linear(2048,512) -> GELU -> Dropout(0.6) -> Linear(512,2).
- Train: LR=1e-3, CosineAnnealingLR; CrossEntropyLoss(label_smoothing=0.1).
- Data: 8-30Hz bandpass + sample-level Z-score per sample; mixed split 60/20/20.
- Every 5 epochs: log validation confusion matrix (collapse check).
"""

import os
import sys
import argparse
import logging
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import (
    balanced_accuracy_score,
    average_precision_score,
    roc_auc_score,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from glob import glob
from copy import deepcopy
from scipy.signal import butter, filtfilt
from torch.optim.lr_scheduler import CosineAnnealingLR

# Project root for imports (EEGDM root, so "from model import ..." works)
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, os.pardir))
sys.path.insert(0, _PROJECT_ROOT)
from model import EEG_DiT_models

# Optional: pandas, mne for SHU-MI loading
try:
    import pandas as pd
    import mne
except ImportError:
    pd = None
    mne = None


def get_1d_sincos_pos_embed(embed_dim, pos):
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.0
    omega = 1.0 / 10000 ** omega
    pos = pos.reshape(-1)
    out = np.einsum("m,d->md", pos, omega)
    emb_sin = np.sin(out)
    emb_cos = np.cos(out)
    emb = np.concatenate([emb_sin, emb_cos], axis=1)
    return emb


class PatchEmbedding(nn.Module):
    def __init__(self, vit_encoder, in_channels, patch_size, emb_size, signal_length):
        super(PatchEmbedding, self).__init__()
        self.patch_size = patch_size
        self.signal_length = signal_length
        self.emb_size = emb_size
        self.proj = vit_encoder.patch_embed.proj
        pretrained_patch_size = self.proj.kernel_size[0]
        num_patches_per_channel = signal_length // pretrained_patch_size
        total_tokens = in_channels * num_patches_per_channel
        self.pos_embed = nn.Parameter(torch.randn(total_tokens, emb_size))

    def initialize_pos_embed(self):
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


class LinearProbingModel(nn.Module):
    """Frozen encoder + last-4-layer concat (2048) + MLP head: LayerNorm -> Linear(512) -> GELU -> Dropout -> Linear(2)."""

    def __init__(self, vit_encoder, input_size, in_channels, segment_size, num_classes):
        super(LinearProbingModel, self).__init__()
        self.patch_embed = PatchEmbedding(
            vit_encoder, in_channels, segment_size, 512, input_size
        )
        self.transformer = vit_encoder.transformer
        self.norm = vit_encoder.norm
        feat_dim = 512 * 4  # last 4 layers concatenated
        self.classifier = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, 512),
            nn.GELU(),
            nn.Dropout(0.6),
            nn.Linear(512, num_classes),
        )
        self._freeze_encoder()

    def _freeze_encoder(self):
        for param in self.patch_embed.parameters():
            param.requires_grad = False
        for param in self.transformer.parameters():
            param.requires_grad = False
        for param in self.norm.parameters():
            param.requires_grad = False
        for param in self.classifier.parameters():
            param.requires_grad = True

    def forward(self, x):
        x = self.patch_embed(x)
        if isinstance(self.transformer, nn.Sequential):
            hidden_states = [x]
            for layer in self.transformer:
                x = layer(x)
                hidden_states.append(x)
            last_four = hidden_states[-4:]
            x = torch.cat([h.mean(dim=1) for h in last_four], dim=1)  # (B, 2048)
        else:
            out = self.transformer(x, output_hidden_states=True)
            last_four = out.hidden_states[-4:]
            x = torch.cat([h.mean(dim=1) for h in last_four], dim=1)
        x = self.classifier(x)
        return x


# ---------------------------------------------------------------------------
# SHU-MI data loading (real data only)
# ---------------------------------------------------------------------------
# Channel mapping: pretrained encoder (EEGDM, from PhysioNet-MI) uses 19 channels in this order:
#   pretrain_19 = [FP1, FP2, F3, F4, C3, C4, P3, P4, O1, O2, F7, F8, T3, T4, T5, T6, FZ, CZ, PZ]
# SHU-MI EDF (sub-xxx_ses-yy_task_motorimagery_eeg.edf) has 32 channels in this order (index -> name):
#   0:Fp1, 1:Fp2, 2:Fz, 3:F3, 4:F4, 5:F7, 6:F8, 7:FC1, 8:FC2, 9:FC5, 10:FC6, 11:Cz, 12:C3, 13:C4,
#   14:T3, 15:T4, 16:A1, 17:A2, 18:CP1, 19:CP2, 20:CP5, 21:CP6, 22:Pz, 23:P3, 24:P4, 25:T5, 26:T6,
#   27:PO3, 28:PO4, 29:Oz, 30:O1, 31:O2
# So x_pretrain_order = x_shumi[SHU_MI_TO_PRETRAIN_19_INDICES] gives (19, T) in pretrain channel order.
SHU_MI_TO_PRETRAIN_19_INDICES = [
    0, 1, 3, 4, 12, 13, 23, 24, 30, 31, 5, 6, 14, 15, 25, 26, 2, 11, 22
]  # FP1,Fp2,F3,F4,C3,C4,P3,P4,O1,O2, F7,F8,T3,T4,T5,T6, Fz,Cz,Pz


def load_shumi_subject_data(eeg_dir, events_dir, subject_id):
    """
    Load one subject's trials (SHU-MI format).
    - EDF: one file per session, 32 ch, 250 Hz; contains full session.
    - TSV: each row = one trial; "sample" = trial start (1-based sample index);
      "duration" = 1000 (4 s * 250 Hz); "value" = 1.0 (left) / 2.0 (right).
    Slicing: segment = eeg[:, (sample-1) : (sample-1)+duration] to align with 1-based sample.
    Returns:
        samples: list of (32, 1000) arrays
        labels: list of int (0=left hand, 1=right hand)
    """
    if pd is None or mne is None:
        raise ImportError("SHU-MI loading requires pandas and mne. Install with: pip install pandas mne")
    samples = []
    labels = []
    for ses_id in range(1, 6):
        edf_path = os.path.join(
            eeg_dir,
            f"sub-{subject_id:03d}_ses-{ses_id:02d}_task_motorimagery_eeg.edf",
        )
        tsv_path = os.path.join(
            events_dir,
            f"sub-{subject_id:03d}_ses-{ses_id:02d}_task_motorimagery_events.tsv",
        )
        if not os.path.exists(edf_path) or not os.path.exists(tsv_path):
            continue
        try:
            raw = mne.io.read_raw_edf(edf_path, preload=True, verbose="ERROR")
        except Exception:
            continue
        eeg_data = raw.get_data(units="uV")  # (32, T)
        try:
            with open(tsv_path, "r") as f:
                first_line = f.readline().strip()
            has_header = any(
                k in first_line.lower()
                for k in ["onset", "sample", "duration", "value", "trial_type"]
            )
            events_df = pd.read_csv(tsv_path, sep="\t", skipinitialspace=True)
            events_df.columns = events_df.columns.str.strip()
            if not has_header and len(events_df.columns) >= 6:
                events_df.columns = [
                    "onset", "duration", "trial_type", "response_time", "sample", "value"
                ]
        except Exception:
            continue
        for col in ["sample", "duration", "value"]:
            if col not in events_df.columns:
                break
        else:
            for _, row in events_df.iterrows():
                try:
                    # sample = trial start index in TSV (1-based); convert to 0-based for slicing
                    sample_one_based = int(float(row["sample"]))
                    start_idx = sample_one_based - 1
                    duration = int(float(row["duration"]))  # 1000 (4 s * 250 Hz)
                    value = float(row["value"])
                except (ValueError, KeyError):
                    continue
                if start_idx + duration > eeg_data.shape[1]:
                    continue
                trial_data = eeg_data[:, start_idx : start_idx + duration]  # (32, 1000)
                if value == 1.0:
                    label = 0  # left
                elif value == 2.0:
                    label = 1  # right
                else:
                    continue
                if trial_data.shape[1] != 1000:
                    continue
                samples.append(trial_data)
                labels.append(label)
    return samples, labels


def butter_bandpass(low_freq, high_freq, fs, order=4):
    nyq = 0.5 * fs
    low = low_freq / nyq
    high = high_freq / nyq
    b, a = butter(order, [low, high], btype="band")
    return b, a


def apply_bandpass_single(sample, low_freq=8, high_freq=30, fs=250, order=4):
    """Apply 8-30 Hz bandpass to one sample (C, T)."""
    b, a = butter_bandpass(low_freq, high_freq, fs, order)
    out = np.zeros_like(sample, dtype=np.float32)
    for c in range(sample.shape[0]):
        out[c] = filtfilt(b, a, sample[c].astype(np.float64)).astype(np.float32)
    return out


class SHUMIDataset(Dataset):
    """
    SHU-MI: (1) 8-30 Hz bandpass, (2) sample-level Z-score, (3) map 32ch -> 19ch in pretrain order.
    Output shape (C, T) = (19, 1000) to match pretrained encoder channel order.
    """

    def __init__(self, data, labels, apply_bandpass=True, eps=1e-8, use_pretrain_channel_order=True):
        self.data = np.asarray(data, dtype=np.float32)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.apply_bandpass = apply_bandpass
        self.eps = eps
        self.use_pretrain_channel_order = use_pretrain_channel_order
        self.ch_indices = np.array(SHU_MI_TO_PRETRAIN_19_INDICES, dtype=np.int64) if use_pretrain_channel_order else None

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        x = self.data[idx].copy()  # (32, 1000)
        if self.apply_bandpass:
            x = apply_bandpass_single(x, low_freq=8, high_freq=30, fs=250, order=4)
        mean = np.mean(x)
        std = np.std(x)
        if std < self.eps:
            std = self.eps
        x = (x - mean) / std
        if self.ch_indices is not None:
            x = x[self.ch_indices]  # (19, 1000) in pretrain channel order
        y = self.labels[idx]
        return torch.from_numpy(x), torch.tensor(y, dtype=torch.long)


def build_shumi_loaders(eeg_dir, events_dir, batch_size, num_workers=0, split_seed=42, train_ratio=0.6, val_ratio=0.2, test_ratio=0.2):
    """Pool all subjects (1-25), then stratified split into train/val/test. Real data only."""
    all_data, all_labels = [], []
    for sid in range(1, 26):
        samples, labels = load_shumi_subject_data(eeg_dir, events_dir, sid)
        all_data.extend(samples)
        all_labels.extend(labels)
    all_data = np.array(all_data, dtype=np.float32)
    all_labels = np.array(all_labels, dtype=np.int64)
    n = len(all_data)
    if n == 0:
        train_data = np.zeros((0, 32, 1000), dtype=np.float32)
        train_labels = np.array([], dtype=np.int64)
        val_data = np.zeros((0, 32, 1000), dtype=np.float32)
        val_labels = np.array([], dtype=np.int64)
        test_data = np.zeros((0, 32, 1000), dtype=np.float32)
        test_labels = np.array([], dtype=np.int64)
    else:
        # Stratified: first split off test (test_ratio), then split remainder into train and val
        idx = np.arange(n)
        idx_train_val, idx_test = train_test_split(
            idx, test_size=test_ratio, stratify=all_labels, random_state=split_seed
        )
        val_size = val_ratio / (train_ratio + val_ratio)  # fraction of train_val that becomes val
        idx_train, idx_val = train_test_split(
            idx_train_val, test_size=val_size, stratify=all_labels[idx_train_val], random_state=split_seed
        )
        train_data = all_data[idx_train]
        train_labels = all_labels[idx_train]
        val_data = all_data[idx_val]
        val_labels = all_labels[idx_val]
        test_data = all_data[idx_test]
        test_labels = all_labels[idx_test]
    train_ds = SHUMIDataset(train_data, train_labels)
    val_ds = SHUMIDataset(val_data, val_labels)
    test_ds = SHUMIDataset(test_data, test_labels)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    return train_loader, val_loader, test_loader


# ---------------------------------------------------------------------------
# Training and evaluation
# ---------------------------------------------------------------------------


def create_logger(logging_dir):
    os.makedirs(logging_dir, exist_ok=True)
    log_file = os.path.join(logging_dir, "log.txt")
    logger = logging.getLogger("linear_probing_shumi")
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


def train_one_epoch(model, train_loader, criterion, optimizer, device):
    model.train()
    total_loss, n_batches = 0.0, 0
    for data, label in train_loader:
        data = data.to(device, non_blocking=True).float()
        label = label.to(device, non_blocking=True).long().view(-1)
        optimizer.zero_grad()
        out = model(data)
        loss = criterion(out, label)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item()
        n_batches += 1
    return total_loss / max(n_batches, 1)


def evaluate_metrics(model, loader, device):
    """Returns (all_labels, all_probs, all_preds) for Balanced Acc, AUC-PR, AUROC."""
    model.eval()
    all_labels = []
    all_probs = []
    all_preds = []
    with torch.no_grad():
        for data, label in loader:
            data = data.to(device).float()
            label = label.cpu().numpy().ravel()
            out = model(data)
            probs = torch.softmax(out, dim=1).cpu().numpy()
            preds = out.argmax(dim=1).cpu().numpy()
            all_labels.extend(label)
            all_probs.extend(probs)
            all_preds.extend(preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    all_preds = np.array(all_preds)
    return all_labels, all_probs, all_preds


def compute_metrics(labels, probs, preds):
    """Balanced Accuracy, AUC-PR, AUROC. Handles edge cases (single class in y_true)."""
    ba = balanced_accuracy_score(labels, preds)
    n_classes = probs.shape[1]
    if len(np.unique(labels)) < 2:
        auc_pr = 0.0
        auroc = 0.0
    else:
        auc_pr = average_precision_score(labels, probs[:, 1])
        auroc = roc_auc_score(labels, probs[:, 1])
    return ba, auc_pr, auroc


def train_run(
    vit_encoder,
    train_loader,
    val_loader,
    test_loader,
    device,
    args,
    run_idx,
    logger,
):
    """Single run: train, validate, return test metrics."""
    vit_copy = deepcopy(vit_encoder)
    model = LinearProbingModel(
        vit_copy,
        input_size=1000,
        in_channels=19,
        segment_size=200,
        num_classes=2,
    )
    model.patch_embed.initialize_pos_embed()
    model = model.to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    best_val_ba = 0.0
    best_state = None
    patience_counter = 0
    for epoch in range(args.epochs):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        scheduler.step()
        labels_v, probs_v, preds_v = evaluate_metrics(model, val_loader, device)
        val_ba, val_aucpr, val_auroc = compute_metrics(labels_v, probs_v, preds_v)
        if logger:
            logger.info(
                f"  Run {run_idx} | Epoch {epoch + 1}/{args.epochs} | "
                f"Train Loss: {train_loss:.4f} | Val BA: {val_ba:.4f} | "
                f"Val AUC-PR: {val_aucpr:.4f} | Val AUROC: {val_auroc:.4f} | LR: {scheduler.get_last_lr()[0]:.2e}"
            )
        if (epoch + 1) % 5 == 0 and logger:
            cm = confusion_matrix(labels_v, preds_v)
            logger.info(f"  Val Confusion Matrix (Epoch {epoch + 1}):\n{cm}")
            n0, n1 = (preds_v == 0).sum(), (preds_v == 1).sum()
            logger.info(f"  Val pred counts: class0={n0}, class1={n1} (collapse check)")
        if val_ba > best_val_ba:
            best_val_ba = val_ba
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
        if patience_counter >= args.patience:
            if logger:
                logger.info(f"  Early stopping at epoch {epoch + 1} (patience={args.patience})")
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    labels_t, probs_t, preds_t = evaluate_metrics(model, test_loader, device)
    test_ba, test_aucpr, test_auroc = compute_metrics(labels_t, probs_t, preds_t)
    return test_ba, test_aucpr, test_auroc


def main():
    parser = argparse.ArgumentParser(
        description="Linear Probing on SHU-MI (frozen EEGDM encoder + linear head)"
    )
    parser.add_argument(
        "--ckpt",
        type=str,
        default="/data3/liyh/pretrain_results/003-EEG_DiT/checkpoints/0320000.pt",
        help="Path to EEGDM checkpoint",
    )
    parser.add_argument(
        "--eeg_dir",
        type=str,
        default="/data3/liutong/data/SHU-MI/eeg",
        help="SHU-MI EEG (EDF) directory",
    )
    parser.add_argument(
        "--events_dir",
        type=str,
        default="/data3/liutong/data/SHU-MI/events",
        help="SHU-MI events (TSV) directory",
    )
    parser.add_argument("--results_dir", type=str, default="./results/linear_probing_shumi")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_runs", type=int, default=5, help="Number of runs for mean ± std")
    parser.add_argument("--num_workers", type=int, default=4)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    os.makedirs(args.results_dir, exist_ok=True)
    exp_index = len(glob(os.path.join(args.results_dir, "*")))
    exp_dir = os.path.join(
        args.results_dir, f"{exp_index:03d}-EEGDM_LinearProbing_SHU-MI"
    )
    os.makedirs(exp_dir, exist_ok=True)
    logger = create_logger(exp_dir)

    logger.info("=" * 60)
    logger.info("Linear Probing on SHU-MI (frozen EEGDM encoder + linear head)")
    logger.info("Data: all subjects (1-25) mixed, stratified split train/val/test (60%/20%/20%)")
    logger.info("=" * 60)

    # Load data
    logger.info("Loading SHU-MI real data...")
    train_loader, val_loader, test_loader = build_shumi_loaders(
        args.eeg_dir, args.events_dir, args.batch_size, args.num_workers,
        split_seed=args.seed, train_ratio=0.6, val_ratio=0.2, test_ratio=0.2
    )
    n_train = len(train_loader.dataset)
    n_val = len(val_loader.dataset)
    n_test = len(test_loader.dataset)
    logger.info(f"Train: {n_train} | Val: {n_val} | Test: {n_test}")

    if n_train == 0:
        logger.error("No training data. Check --eeg_dir and --events_dir.")
        return

    # Load pretrained encoder
    logger.info(f"Loading pretrained encoder from: {args.ckpt}")
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    state = ckpt.get("model", ckpt)
    pretrained = EEG_DiT_models["EEG_DiT_large"](
        input_size=6000, in_channels=19, segment_size=200, Encoder_type="EEG_ViT_large"
    )
    pretrained.load_state_dict(state)
    vit_encoder = pretrained.y_embedder.vit_encoder
    del pretrained, ckpt, state
    torch.cuda.empty_cache()

    # Multiple runs for mean ± std
    all_ba, all_aucpr, all_auroc = [], [], []
    seeds = [args.seed + r for r in range(args.n_runs)]
    for run_idx, run_seed in enumerate(seeds):
        set_seed(run_seed)
        test_ba, test_aucpr, test_auroc = train_run(
            vit_encoder,
            train_loader,
            val_loader,
            test_loader,
            device,
            args,
            run_idx + 1,
            logger,
        )
        all_ba.append(test_ba)
        all_aucpr.append(test_aucpr)
        all_auroc.append(test_auroc)
        logger.info(
            f"  Run {run_idx + 1} Test | BA: {test_ba:.4f} | AUC-PR: {test_aucpr:.4f} | AUROC: {test_auroc:.4f}"
        )
        torch.cuda.empty_cache()

    mean_ba = np.mean(all_ba)
    std_ba = np.std(all_ba)
    mean_aucpr = np.mean(all_aucpr)
    std_aucpr = np.std(all_aucpr)
    mean_auroc = np.mean(all_auroc)
    std_auroc = np.std(all_auroc)

    logger.info("")
    logger.info("=" * 60)
    logger.info("SHU-MI Linear Probing Results (mean ± std over {} runs)".format(args.n_runs))
    logger.info("=" * 60)
    logger.info("Balanced Accuracy:  {:.4f} ± {:.4f}".format(mean_ba, std_ba))
    logger.info("AUC-PR:            {:.4f} ± {:.4f}".format(mean_aucpr, std_aucpr))
    logger.info("AUROC:             {:.4f} ± {:.4f}".format(mean_auroc, std_auroc))
    logger.info("=" * 60)

    # Console output for paper-style reporting
    print("")
    print("=" * 60)
    print("SHU-MI Linear Probing – Final Results (mean ± standard deviation)")
    print("=" * 60)
    print("Balanced Accuracy:  {:.4f} ± {:.4f}".format(mean_ba, std_ba))
    print("AUC-PR:             {:.4f} ± {:.4f}".format(mean_aucpr, std_aucpr))
    print("AUROC:              {:.4f} ± {:.4f}".format(mean_auroc, std_auroc))
    print("=" * 60)

    results_path = os.path.join(exp_dir, "results.txt")
    with open(results_path, "w") as f:
        f.write("Linear Probing SHU-MI (real data only)\n")
        f.write("Data: all subjects (1-25) mixed, stratified split 60%/20%/20%\n")
        f.write("=" * 60 + "\n")
        for i in range(args.n_runs):
            f.write(
                "Run {}: BA={:.4f}, AUC-PR={:.4f}, AUROC={:.4f}\n".format(
                    i + 1, all_ba[i], all_aucpr[i], all_auroc[i]
                )
            )
        f.write("=" * 60 + "\n")
        f.write("Balanced Accuracy:  {:.4f} ± {:.4f}\n".format(mean_ba, std_ba))
        f.write("AUC-PR:             {:.4f} ± {:.4f}\n".format(mean_aucpr, std_aucpr))
        f.write("AUROC:              {:.4f} ± {:.4f}\n".format(mean_auroc, std_auroc))
    logger.info("Results saved to {}".format(results_path))


if __name__ == "__main__":
    main()
