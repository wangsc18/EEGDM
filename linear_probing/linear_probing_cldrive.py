#!/usr/bin/env python3
"""
Linear Probing on CL-Drive using pre-trained EEGDM encoder (optimized).
- Frozen encoder; last-4-layer feature fusion + LayerNorm + Dropout + linear head.
- Sample-level Z-score along time dimension. Label smoothing, CosineAnnealingWarmRestarts.
- Per-fold per-class accuracy (Low/Med/High) reported.
"""

import os
import sys
import argparse
import logging
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, Dataset
from sklearn.model_selection import KFold
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score, accuracy_score
from glob import glob
from copy import deepcopy

# Project root for imports
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
from model import EEG_DiT_models
from Dataset import create_CLDrive_Dataset


def get_1d_sincos_pos_embed(embed_dim, pos):
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.
    omega = 1. / 10000 ** omega
    pos = pos.reshape(-1)
    out = np.einsum('m,d->md', pos, omega)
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
            channel_tokens = self.proj(x[:, i : i + 1, :]).flatten(2).transpose(1, 2)
            tokens.append(channel_tokens)
        x = torch.cat(tokens, dim=1)
        x = x + self.pos_embed
        return x


def _get_last_k_layer_outputs(transformer, x, k=4):
    """Return list of k tensors (B, N, D) from the last k layers."""
    if isinstance(transformer, nn.Sequential):
        layer_outputs = []
        for i, layer in enumerate(transformer):
            x = layer(x)
            if i >= len(transformer) - k:
                layer_outputs.append(x)
        return layer_outputs
    # HuggingFace-style encoder: try output_hidden_states
    try:
        out = transformer(x, output_hidden_states=True)
        if hasattr(out, "hidden_states") and out.hidden_states is not None:
            hidden_states = out.hidden_states
            return list(hidden_states[-k:])
    except TypeError:
        pass
    out = transformer(x)
    last = out.last_hidden_state if hasattr(out, "last_hidden_state") else out
    return [last] * k


class LinearProbingModel(nn.Module):
    """Frozen encoder + last-4-layer feature fusion + LayerNorm + Dropout + linear head."""

    def __init__(self, vit_encoder, input_size, in_channels, segment_size, num_classes, dropout=0.3):
        super(LinearProbingModel, self).__init__()
        self.patch_embed = PatchEmbedding(
            vit_encoder, in_channels, segment_size, 512, input_size
        )
        self.transformer = vit_encoder.transformer
        self.norm = vit_encoder.norm
        self.num_layers_fuse = 4
        feat_dim = 512 * self.num_layers_fuse  # 2048
        self.layer_norm = nn.LayerNorm(feat_dim)
        self.dropout = nn.Dropout(dropout)
        self.linear_head = nn.Linear(feat_dim, num_classes)
        self._freeze_encoder()

    def _freeze_encoder(self):
        for param in self.patch_embed.parameters():
            param.requires_grad = False
        for param in self.transformer.parameters():
            param.requires_grad = False
        for param in self.norm.parameters():
            param.requires_grad = False
        for param in self.layer_norm.parameters():
            param.requires_grad = True
        for param in self.linear_head.parameters():
            param.requires_grad = True

    def forward(self, x):
        x = self.patch_embed(x)
        layer_outputs = _get_last_k_layer_outputs(self.transformer, x, k=self.num_layers_fuse)
        # (B, N, 512) each -> mean(dim=1) -> (B, 512), concat -> (B, 2048)
        feats = torch.cat([z.mean(dim=1) for z in layer_outputs], dim=1)
        feats = self.layer_norm(feats)
        feats = self.dropout(feats)
        return self.linear_head(feats)


class SampleLevelZScoreDataset(Dataset):
    """Z-score along the time dimension (axis=1) per channel, so Encoder input is strictly normalized."""

    def __init__(self, base_dataset, eps=1e-8):
        self.base_dataset = base_dataset
        self.eps = eps

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        data, label = self.base_dataset[idx]
        if isinstance(data, torch.Tensor):
            data = data.cpu().numpy()
        else:
            data = np.asarray(data, dtype=np.float32)
        # Strict Z-score along time dimension: shape (C, T) -> per channel (axis=1)
        mean = np.mean(data, axis=1, keepdims=True)
        std = np.std(data, axis=1, keepdims=True)
        std = np.where(std < self.eps, self.eps, std)
        data = (data - mean) / std
        out_data = torch.from_numpy(data.astype(np.float32)).clone()
        out_label = label.clone().detach().long() if isinstance(label, torch.Tensor) else torch.tensor(label, dtype=torch.long)
        return out_data, out_label


def create_logger(logging_dir):
    os.makedirs(logging_dir, exist_ok=True)
    log_file = os.path.join(logging_dir, "log.txt")
    logger = logging.getLogger("linear_probing")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter(
        "[%(asctime)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    )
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


class LabelSmoothingCrossEntropy(nn.Module):
    def __init__(self, smoothing=0.1):
        super().__init__()
        self.smoothing = smoothing

    def forward(self, pred, target):
        n_classes = pred.size(-1)
        log_probs = nn.functional.log_softmax(pred, dim=-1)
        with torch.no_grad():
            smooth_labels = torch.full_like(log_probs, self.smoothing / (n_classes - 1))
            smooth_labels.scatter_(1, target.unsqueeze(1), 1.0 - self.smoothing)
        return torch.mean(torch.sum(-smooth_labels * log_probs, dim=-1))


def train_one_fold(
    model, train_loader, val_loader, device, args, fold_idx, logger
):
    criterion = LabelSmoothingCrossEntropy(smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=args.scheduler_T0, T_mult=2
    )
    best_val_acc = 0.0
    best_state = None
    patience_counter = 0
    patience = args.patience

    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0
        n_batches = 0
        for data, label in train_loader:
            data = data.to(device).float()
            label = label.to(device).long().squeeze()
            optimizer.zero_grad()
            out = model(data)
            loss = criterion(out, label)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            running_loss += loss.item()
            n_batches += 1
        scheduler.step()

        avg_loss = running_loss / max(n_batches, 1)

        model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for data, label in val_loader:
                data = data.to(device).float()
                label = label.to(device).long().squeeze()
                out = model(data)
                pred = out.argmax(dim=1)
                all_preds.extend(pred.cpu().numpy())
                all_labels.extend(label.cpu().numpy())

        val_acc = balanced_accuracy_score(all_labels, all_preds)

        if logger and (epoch + 1) % 10 == 0:
            logger.info(
                f"  Fold {fold_idx} | Epoch {epoch + 1}/{args.epochs} | "
                f"Train Loss: {avg_loss:.4f} | Val Balanced Acc: {val_acc:.4f} | LR: {scheduler.get_last_lr()[0]:.2e}"
            )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= patience:
            if logger:
                logger.info(
                    f"  Early stopping at epoch {epoch + 1} (patience={patience})"
                )
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def _per_class_accuracy(labels, preds, num_classes=3):
    """Return list of accuracies for classes 0, 1, 2 (Low, Med, High)."""
    labels, preds = np.asarray(labels), np.asarray(preds)
    accs = []
    for c in range(num_classes):
        mask = labels == c
        if mask.sum() == 0:
            accs.append(0.0)
        else:
            accs.append(accuracy_score(labels[mask], preds[mask]))
    return accs


def evaluate(model, loader, device, num_classes=3):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for data, label in loader:
            data = data.to(device).float()
            label = label.to(device).long().squeeze()
            out = model(data)
            pred = out.argmax(dim=1)
            all_preds.extend(pred.cpu().numpy())
            all_labels.extend(label.cpu().numpy())
    all_labels = np.array(all_labels)
    all_preds = np.array(all_preds)
    ba = balanced_accuracy_score(all_labels, all_preds)
    kappa = cohen_kappa_score(all_labels, all_preds)
    wf1 = f1_score(all_labels, all_preds, average="weighted")
    per_class_acc = _per_class_accuracy(all_labels, all_preds, num_classes)
    return ba, kappa, wf1, per_class_acc


def main():
    parser = argparse.ArgumentParser(description="Linear Probing on CL-Drive (EEGDM encoder)")
    parser.add_argument(
        "--ckpt",
        type=str,
        default="/data3/liyh/pretrain_results/003-EEG_DiT/checkpoints/0320000.pt",
        help="Path to EEGDM checkpoint",
    )
    parser.add_argument(
        "--processed_file",
        type=str,
        default="/data3/liutong/data/CL-Drive/processed/cldrive_processed.pkl",
        help="Path to CL-Drive processed pkl",
    )
    parser.add_argument("--results_dir", type=str, default="./results/linear_probing_cldrive")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--label_smoothing", type=float, default=0.1)
    parser.add_argument("--scheduler_T0", type=int, default=10, help="T_0 for CosineAnnealingWarmRestarts")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_splits", type=int, default=10)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Result directory
    os.makedirs(args.results_dir, exist_ok=True)
    exp_index = len(glob(os.path.join(args.results_dir, "*")))
    exp_dir = os.path.join(
        args.results_dir, f"{exp_index:03d}-EEGDM_LinearProbing_CLDrive"
    )
    os.makedirs(exp_dir, exist_ok=True)
    logger = create_logger(exp_dir)

    logger.info("=" * 60)
    logger.info("Linear Probing on CL-Drive (frozen EEGDM encoder + linear head)")
    logger.info("=" * 60)

    # Load CL-Drive (real data only, no synthetic)
    base_dataset, subject_ids = create_CLDrive_Dataset(
        args.processed_file,
        normalize_by_subject=False,
        scaler_type="zscore",
    )
    dataset = SampleLevelZScoreDataset(base_dataset)
    n_samples = len(dataset)
    logger.info(f"Dataset size: {n_samples}, subjects: {len(np.unique(subject_ids))}")

    # 10-fold CV on sample indices (random split)
    kf = KFold(n_splits=args.n_splits, shuffle=True, random_state=args.seed)
    indices = np.arange(n_samples)

    all_ba, all_kappa, all_f1 = [], [], []
    all_per_class_acc = []  # list of list: each fold -> [acc_low, acc_med, acc_high]

    # Load pretrained model once
    pretrained = EEG_DiT_models["EEG_DiT_large"](
        input_size=6000, in_channels=19, segment_size=200, Encoder_type="EEG_ViT_large"
    )
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    state = ckpt.get("model", ckpt)
    pretrained.load_state_dict(state)
    vit_encoder = pretrained.y_embedder.vit_encoder
    del pretrained, ckpt, state
    torch.cuda.empty_cache()
    logger.info(f"Pretrained encoder loaded from: {args.ckpt}")

    for fold_idx, (train_idx, test_idx) in enumerate(kf.split(indices)):
        logger.info("")
        logger.info(f"--- Fold {fold_idx + 1}/{args.n_splits} ---")
        logger.info(f"  Train samples: {len(train_idx)}, Test samples: {len(test_idx)}")

        # Split train into train/val (e.g. 80/20 of train)
        np.random.seed(args.seed + fold_idx)
        np.random.shuffle(train_idx)
        n_val = max(1, int(0.2 * len(train_idx)))
        val_idx = train_idx[:n_val]
        train_idx_final = train_idx[n_val:]

        train_set = Subset(dataset, train_idx_final)
        val_set = Subset(dataset, val_idx)
        test_set = Subset(dataset, test_idx)

        train_loader = DataLoader(
            train_set, batch_size=args.batch_size, shuffle=True, num_workers=4
        )
        val_loader = DataLoader(
            val_set, batch_size=args.batch_size, shuffle=False, num_workers=4
        )
        test_loader = DataLoader(
            test_set, batch_size=args.batch_size, shuffle=False, num_workers=4
        )

        vit_copy = deepcopy(vit_encoder)
        model = LinearProbingModel(
            vit_copy,
            input_size=2000,
            in_channels=4,
            segment_size=200,
            num_classes=3,
            dropout=0.3,
        )
        model.patch_embed.initialize_pos_embed()
        model = model.to(device)

        model = train_one_fold(
            model, train_loader, val_loader, device, args, fold_idx + 1, logger
        )

        ba, kappa, wf1, per_class_acc = evaluate(model, test_loader, device, num_classes=3)
        all_ba.append(ba)
        all_kappa.append(kappa)
        all_f1.append(wf1)
        all_per_class_acc.append(per_class_acc)

        acc_low, acc_med, acc_high = per_class_acc[0], per_class_acc[1], per_class_acc[2]
        logger.info(
            f"  Fold {fold_idx + 1} Test | "
            f"Balanced Acc: {ba:.4f} | Kappa: {kappa:.4f} | Weighted F1: {wf1:.4f}"
        )
        logger.info(
            f"  Fold {fold_idx + 1} Per-class Acc | Low: {acc_low:.4f} | Med: {acc_med:.4f} | High: {acc_high:.4f}"
        )

        del model, vit_copy
        torch.cuda.empty_cache()

    mean_ba = np.mean(all_ba)
    std_ba = np.std(all_ba)
    mean_kappa = np.mean(all_kappa)
    std_kappa = np.std(all_kappa)
    mean_f1 = np.mean(all_f1)
    std_f1 = np.std(all_f1)

    # Per-class mean accuracy across folds (to see which class drags down Balanced Acc)
    mean_low = np.mean([a[0] for a in all_per_class_acc])
    mean_med = np.mean([a[1] for a in all_per_class_acc])
    mean_high = np.mean([a[2] for a in all_per_class_acc])
    std_low = np.std([a[0] for a in all_per_class_acc])
    std_med = np.std([a[1] for a in all_per_class_acc])
    std_high = np.std([a[2] for a in all_per_class_acc])

    logger.info("")
    logger.info("=" * 60)
    logger.info("10-Fold Cross-Validation Results (mean ± std)")
    logger.info("=" * 60)
    logger.info(f"Balanced Accuracy:  {mean_ba:.4f} ± {std_ba:.4f}")
    logger.info(f"Cohen's Kappa:      {mean_kappa:.4f} ± {std_kappa:.4f}")
    logger.info(f"Weighted F1:        {mean_f1:.4f} ± {std_f1:.4f}")
    logger.info("Per-class accuracy (which class may drag down Balanced Acc):")
    logger.info(f"  Low:  {mean_low:.4f} ± {std_low:.4f}")
    logger.info(f"  Med:  {mean_med:.4f} ± {std_med:.4f}")
    logger.info(f"  High: {mean_high:.4f} ± {std_high:.4f}")
    logger.info("=" * 60)

    print("\n" + "=" * 60)
    print("10-Fold Linear Probing Results (mean ± standard deviation)")
    print("=" * 60)
    print(f"Balanced Accuracy:  {mean_ba:.4f} ± {std_ba:.4f}")
    print(f"Cohen's Kappa:      {mean_kappa:.4f} ± {std_kappa:.4f}")
    print(f"Weighted F1:        {mean_f1:.4f} ± {std_f1:.4f}")
    print("Per-class accuracy (Low / Med / High):")
    print(f"  Low:  {mean_low:.4f} ± {std_low:.4f}")
    print(f"  Med:  {mean_med:.4f} ± {std_med:.4f}")
    print(f"  High: {mean_high:.4f} ± {std_high:.4f}")
    print("=" * 60)

    results_path = os.path.join(exp_dir, "results.txt")
    with open(results_path, "w") as f:
        f.write("Linear Probing CL-Drive - 10-Fold CV (optimized)\n")
        f.write("=" * 60 + "\n")
        for i in range(args.n_splits):
            pc = all_per_class_acc[i]
            f.write(
                f"Fold {i + 1}: BA={all_ba[i]:.4f}, Kappa={all_kappa[i]:.4f}, F1={all_f1[i]:.4f} | "
                f"Low={pc[0]:.4f}, Med={pc[1]:.4f}, High={pc[2]:.4f}\n"
            )
        f.write("=" * 60 + "\n")
        f.write(f"Balanced Accuracy:  {mean_ba:.4f} ± {std_ba:.4f}\n")
        f.write(f"Cohen's Kappa:      {mean_kappa:.4f} ± {std_kappa:.4f}\n")
        f.write(f"Weighted F1:        {mean_f1:.4f} ± {std_f1:.4f}\n")
        f.write("Per-class accuracy:\n")
        f.write(f"  Low:  {mean_low:.4f} ± {std_low:.4f}\n")
        f.write(f"  Med:  {mean_med:.4f} ± {std_med:.4f}\n")
        f.write(f"  High: {mean_high:.4f} ± {std_high:.4f}\n")
    logger.info(f"Results saved to {results_path}")


if __name__ == "__main__":
    main()
