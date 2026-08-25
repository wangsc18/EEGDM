# EEGDM: Learning EEG Representation with Latent Diffusion Model

Official code for **EEGDM**, a self-supervised EEG foundation model that learns representations by
leveraging diffusion-based EEG generation as a self-supervised objective. EEGDM combines a
PCA-refined latent space, a channel-augmented conditioning encoder, and a Latent Diffusion
Transformer (DiT) denoiser to learn transferable EEG representations across diverse downstream tasks.

## Overview

EEGDM is a latent diffusion framework: an EEG encoder (ViT) transforms raw signals and their channel
augmentations into compact representations, which condition a DiT denoiser to reconstruct the original
EEG from noise in a PCA-compressed latent space. The encoder, trained end-to-end through this generative
objective, learns representations that transfer to clinical diagnosis, BCI, and emotion-recognition tasks.

## Installation

```bash
conda create -n eegdm python=3.9
conda activate eegdm
pip install -r requirements.txt
```

## Data Preparation

### Pre-training: TUEG

We follow the TUEG preprocessing pipeline of [CBraMod](https://github.com/wjq-learning/CBraMod). Raw
EDF files are filtered (0.3–75 Hz), notch-filtered (60 Hz), resampled to 200 Hz, and segmented into
30-second samples (19 channels × 6000 time points), stored in an LMDB database.

```bash
# Edit the input/output paths in the script, then run:
python preprocessing/preprocessing_tueg_for_pretraining.py
```

### Downstream datasets

| Dataset | Task | Script (preprocessing) |
|---------|------|------------------------|
| TUEV | 6-class event classification | `preprocessing/preprocessing_tuev.py` |
| TUAB | abnormal detection | `preprocessing/preprocessing_tuev.py` |
| SHU-MI | motor imagery | `preprocessing/preprocess_SHU.py` |
| CL-Drive | cognitive load | `preprocessing/preprocessing_cldrive.py` |
| Seed-VII | emotion recognition | (provided as subject `*.pkl`) |
| DMER | emotion distribution | (provided as processed files) |

## Pre-training

```bash
python train.py
```

The default configuration trains EEGDM on TUEG using 4×A100 GPUs, batch size 32, for ~329K steps
(~113 wall-clock hours). Key hyperparameters are in the script header and Supplementary Material (Table S1).

## Pre-trained Weights

Pre-trained checkpoints are available on Hugging Face:
[https://huggingface.co/limbovo/EEGDM](https://huggingface.co/limbovo/EEGDM)

```bash
pip install -U huggingface_hub
hf download limbovo/EEGDM --local-dir ./checkpoints
```

| Checkpoint | Description | Purpose |
|-----------|-------------|---------|
| `eegdm_pca_aug.pt` | Main model (TUEG + PCA + channel augmentation) | All downstream tasks |
| `eegdm_none.pt` | No PCA, no augmentation | Ablation |
| `eegdm_pca.pt` | PCA only | Ablation |
| `eegdm_aug.pt` | Augmentation only | Ablation |

## Downstream Fine-tuning

```bash
# TUEV
python finetune/Encoder_finetune.py --ckpt <path>/eegdm_pca_aug.pt

# Seed-VII (full fine-tuning)
python finetune/finetune_seedvii.py --ckpt <path>/eegdm_pca_aug.pt --finetune

# TUAB / SHU-MI / CL-Drive / DMER
python finetune/finetune_tuab.py --ckpt <path>/eegdm_pca_aug.pt
python finetune/finetune_shumi.py --ckpt <path>/eegdm_pca_aug.pt
python finetune/finetune_cldrive.py --ckpt <path>/eegdm_pca_aug.pt
python finetune/run_dmer_finetuning.py --ckpt <path>/eegdm_pca_aug.pt
```

## Linear Probing

```bash
python linear_probing/linear_probing_tuev.py --ckpt <path>/eegdm_pca_aug.pt --head_type linear
python linear_probing/linear_probing_seedvii.py --ckpt <path>/eegdm_pca_aug.pt   # frozen encoder
```

## Synthetic Data Generation

```bash
# CL-Drive augmentation
python generation/generate_synthetic_data.py --ckpt <path>/eegdm_pca_aug.pt

# TUEV / SHU-MI augmentation
python generation/generate_tuev_synthetic.py --ckpt <path>/eegdm_pca_aug.pt
python generation/generate_shumi_synthetic.py --ckpt <path>/eegdm_pca_aug.pt
```

## Visualization

```bash
# Ablation t-SNE (four conditions) with Fisher Discriminant Ratio
python visualization/tsne_tuev_diagnosis.py \
    --ckpt_none <path>/eegdm_none.pt \
    --ckpt_pca  <path>/eegdm_pca.pt \
    --ckpt_aug  <path>/eegdm_aug.pt \
    --ckpt_full <path>/eegdm_pca_aug.pt
```

## Baselines

We reproduce EEGPT, LaBraM, and CBraMod under identical data splits:

```bash
# LaBraM (requires LaBraM official checkpoint)
python finetune/finetune_labram.py

# CBraMod (dependencies bundled in finetune/cbramod/)
cd finetune/cbramod && python finetune_main.py --downstream_dataset TUEV

# EEGPT (dependencies bundled in finetune/EEGPT/Modules)
python finetune/finetune_EEGPT_DMER.py
python finetune/finetune_EEGPT_SHUMI.py
```

Note: baseline checkpoints (LaBraM, CBraMod, EEGPT) are obtained from their respective official
repositories.

## Citation

```bibtex
@article{wang2025eegdm,
  title={EEGDM: Learning EEG Representation with Latent Diffusion Model},
  author={Wang, Shaocong and Liu, Tong and Li, Yihan and others},
  journal={IEEE Transactions on Biomedical Engineering},
  year={2025}
}
```

## License

This repository is released for research purposes. See the license file for details.
