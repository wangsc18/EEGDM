#!/usr/bin/env python3
"""
TUEV Feature t-SNE Ablation Diagnostic.
Compares four conditions: None / PCA-only / Aug-only / PCA+Aug via 2×2 t-SNE plot.

Usage:
    python tsne_tuev_diagnosis.py \
        --ckpt_none /path/to/no_pca_no_aug.pt \
        --ckpt_pca /path/to/pca_no_aug.pt \
        --ckpt_aug /path/to/no_pca_aug.pt \
        --ckpt_full /path/to/pca_aug.pt \
        --data_dir /data3/liyh/TUEV_refine
"""

import os, sys, argparse, pickle
import numpy as np
import torch, torch.nn as nn
from glob import glob
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(THIS_DIR, ".."))
sys.path.insert(0, REPO_ROOT)
from model import EEG_DiT_models, EEG_DiT_large_noPCA

INPUT_CHANNELS = 16
INPUT_LENGTH = 1000
PATCH_SIZE = 200
EMB_SIZE = 512
PRETRAIN_CHANNELS = 19
NUM_CLASSES = 6
CLASS_NAMES = ["SPSW", "GPED", "PLED", "EYEM", "ARTF", "BCKG"]
TARGET_CLASSES = list(range(NUM_CLASSES))
N_SAMPLES_PER_CLASS = 500  # balanced subsample for visualization

LABELS = {
    "none": "No PCA + No Aug",
    "pca": "PCA Only",
    "aug": "Aug Only",
    "full": "PCA + Aug",
}


def get_1d_sincos_pos_embed(embed_dim, pos):
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.0
    omega = 1.0 / (10000 ** omega)
    pos = pos.reshape(-1)
    out = np.einsum("m,d->md", pos, omega)
    return np.concatenate([np.sin(out), np.cos(out)], axis=1)


class PatchEmbedding(nn.Module):
    def __init__(self, vit_encoder, in_channels, patch_size, emb_size, signal_length):
        super().__init__()
        self.proj = vit_encoder.patch_embed.proj
        num_patches = signal_length // patch_size
        total_tokens = in_channels * num_patches
        self.pos_embed = nn.Parameter(torch.randn(total_tokens, emb_size))

    def init_pos_embed_sincos(self):
        pos_embed = get_1d_sincos_pos_embed(self.pos_embed.shape[-1], np.arange(self.pos_embed.shape[0]))
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float())

    def forward(self, x):
        B, C, L = x.shape
        tokens = []
        for i in range(C):
            channel_tokens = self.proj(x[:, i:i+1, :]).flatten(2).transpose(1, 2)
            tokens.append(channel_tokens)
        x = torch.cat(tokens, dim=1)
        x = x + self.pos_embed
        return x


class FeatureExtractor(nn.Module):
    def __init__(self, vit_encoder):
        super().__init__()
        self.patch_embed = PatchEmbedding(vit_encoder, INPUT_CHANNELS, PATCH_SIZE, EMB_SIZE, INPUT_LENGTH)
        self.transformer = vit_encoder.transformer
        self.norm = nn.LayerNorm(EMB_SIZE)
        self.patch_embed.init_pos_embed_sincos()

    def forward(self, x):
        x = self.patch_embed(x)
        if isinstance(self.transformer, nn.Sequential):
            x = self.transformer(x)
        else:
            x = self.transformer(x).last_hidden_state
        x = self.norm(x)
        return x.mean(dim=1)


def load_tuev_samples(data_dir, split="processed_train"):
    split_dir = os.path.join(data_dir, split)
    pkl_files = sorted(glob(os.path.join(split_dir, "*.pkl")))
    signals, labels = [], []
    for p in pkl_files:
        with open(p, "rb") as f:
            obj = pickle.load(f)
        sig = np.asarray(obj["signal"], dtype=np.float32)
        lab = int(np.asarray(obj["label"]).flat[0]) - 1
        if sig.shape != (INPUT_CHANNELS, INPUT_LENGTH):
            continue
        if lab < 0 or lab >= NUM_CLASSES:
            continue
        scaler = StandardScaler()
        sig = scaler.fit_transform(sig.T).T.astype(np.float32)
        signals.append(sig)
        labels.append(lab)
    return np.stack(signals, axis=0), np.array(labels, dtype=np.int64)


def load_encoder(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt.get("model", ckpt)
    # Auto-detect PCA components from checkpoint
    if "x_embedder.linear.weight" in state:
        pca_components = state["x_embedder.linear.weight"].shape[1]
    else:
        pca_components = 20  # default
    print(f"  Detected pca_components={pca_components} (patch_dim from x_embedder)")

    model = EEG_DiT_large_noPCA(
        input_size=6000, in_channels=19, segment_size=200,
        Encoder_type="EEG_ViT_large"
    ) if pca_components == 200 else EEG_DiT_models["EEG_DiT_large"](
        input_size=6000, in_channels=19, segment_size=200,
        Encoder_type="EEG_ViT_large"
    )
    model.load_state_dict(state, strict=False)
    vit_encoder = model.y_embedder.vit_encoder
    del model
    torch.cuda.empty_cache()
    extractor = FeatureExtractor(vit_encoder).to(device)
    extractor.eval()
    return extractor


def extract_features_for_condition(extractor, all_sig, all_lab, device, batch_size):
    features, labels_used = [], []
    for cls in TARGET_CLASSES:
        idx = np.where(all_lab == cls)[0]
        n_take = min(N_SAMPLES_PER_CLASS, len(idx)) if N_SAMPLES_PER_CLASS else len(idx)
        chosen = np.random.RandomState(42).choice(idx, size=n_take, replace=False) if n_take < len(idx) else idx
        for start in range(0, n_take, batch_size):
            end = min(start + batch_size, n_take)
            batch = torch.tensor(all_sig[chosen[start:end]], dtype=torch.float32).to(device)
            with torch.no_grad():
                feats = extractor(batch).cpu().numpy()
            features.append(feats)
            labels_used.extend([cls] * (end - start))
    return np.concatenate(features, axis=0), np.array(labels_used)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_none", type=str, default="/data3/liyh/pretrain_noaugpca_results/000-EEG_DiT/checkpoints/0320000.pt", help="No PCA, No Aug checkpoint")
    parser.add_argument("--ckpt_pca", type=str, default="/data3/liyh/pretrain_noaug_results/000-EEG_DiT/checkpoints/0320000.pt", help="PCA Only checkpoint")
    parser.add_argument("--ckpt_aug", type=str, default="/data3/liyh/pretrain_results/004-EEG_DiT/checkpoints/0320000.pt", help="Aug Only checkpoint")
    parser.add_argument("--ckpt_full", type=str, default="/data3/liyh/pretrain_results/003-EEG_DiT/checkpoints/0320000.pt", help="PCA + Aug checkpoint")
    parser.add_argument("--data_dir", type=str, default="/data3/liyh/TUEV_refine")
    parser.add_argument("--output_dir", type=str, default="./tsne_ablation")
    parser.add_argument("--perplexity", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=64)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load TUEV test data only
    print(f"Loading TUEV test from {args.data_dir} ...")
    test_sig, test_lab = load_tuev_samples(args.data_dir, "processed_eval")
    all_sig, all_lab = test_sig, test_lab
    print(f"Test samples: {len(all_sig)}")

    ckpts = {
        "none": args.ckpt_none,
        "pca": args.ckpt_pca,
        "aug": args.ckpt_aug,
        "full": args.ckpt_full,
    }

    # Extract features for each condition
    all_2d = {}
    all_lbl = {}
    fdr_dict = {}
    for key, ckpt_path in ckpts.items():
        print(f"\n=== {key}: {LABELS[key]} ===")
        extractor = load_encoder(ckpt_path, device)
        feats, lbls = extract_features_for_condition(extractor, all_sig, all_lab, device, args.batch_size)
        print(f"Features: {feats.shape}")

        # FDR computed on raw 512-dim features (BEFORE t-SNE)
        grand_mean = feats.mean(axis=0)
        classes = np.unique(lbls)
        between = sum(len(feats[lbls==c]) * ((feats[lbls==c].mean(axis=0) - grand_mean)**2).sum() for c in classes)
        within = sum(((feats[lbls==c] - feats[lbls==c].mean(axis=0))**2).sum() for c in classes)
        fdr = between / within if within > 0 else 0
        fdr_dict[key] = fdr
        print(f"  FDR (on 512-D features): {fdr:.4f}")

        # Run t-SNE
        tsne = TSNE(n_components=2, perplexity=args.perplexity, random_state=42, n_jobs=-1)
        emb_2d = tsne.fit_transform(feats)
        all_2d[key] = emb_2d
        all_lbl[key] = lbls
        del extractor
        torch.cuda.empty_cache()

    # Plot 2×2 comparison
    colors = {0: "#E74C3C", 1: "#3498DB", 2: "#2ECC71", 3: "#F39C12", 4: "#9B59B6", 5: "#1ABC9C"}
    subplot_labels = ["(a) No PCA + No Aug", "(b) PCA Only", "(c) Aug Only", "(d) PCA + Aug"]

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    for ax, key, sub_label in zip(axes.flat, LABELS.keys(), subplot_labels):
        emb = all_2d[key]
        lbl = all_lbl[key]
        for cls in TARGET_CLASSES:
            mask = lbl == cls
            ax.scatter(emb[mask, 0], emb[mask, 1],
                       c=colors[cls], label=CLASS_NAMES[cls],
                       alpha=0.5, s=6)
        ax.set_title(f"{sub_label}\nFDR = {fdr_dict[key]:.3f}", fontsize=12, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])

    # Shared legend
    handles = [plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=colors[c],
                          markersize=8, label=CLASS_NAMES[c]) for c in TARGET_CLASSES]
    fig.legend(handles=handles, loc="lower center", ncol=len(TARGET_CLASSES),
               fontsize=10, frameon=False, bbox_to_anchor=(0.5, -0.02))
    plt.tight_layout(rect=[0, 0.04, 1, 1.0])
    save_path = os.path.join(args.output_dir, "tsne_pca_aug_ablation.png")
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"\nSaved to {save_path}")


if __name__ == "__main__":
    main()
