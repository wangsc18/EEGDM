"""
TUEV 分类定向生成脚本

用途：
1. 从 TUEV processed_train 中筛选某一类真实样本作为条件；
2. 调用预训练 EEGDM 扩散模型生成同类伪样本；
3. 以 TUEV 原始 .pkl 格式保存生成结果，便于后续直接并入训练集。

TUEV 单样本格式：
{
    "signal": np.ndarray,  # shape (16, 1000), float32
    "label": int           # 原始标签范围 1..6
}
"""

import os
import sys
import math
import pickle
import argparse
from glob import glob

import numpy as np
import torch
from tqdm import tqdm


THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(THIS_DIR, ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from model import EEG_DiT_models, PCAEmbedder
from diffusion import create_diffusion
from Augmentation import random_augmentation


NUM_CLASSES = 6
TUEV_CHANNELS = 16
TUEV_LENGTH = 1000
MODEL_CHANNELS = 19
MODEL_LENGTH = 6000
SEGMENT_SIZE = 200
PCA_COMPONENTS = 10


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def resolve_target_class(args) -> int:
    if args.target_class is not None and args.target_label_raw is not None:
        raise ValueError("`--target_class` 和 `--target_label_raw` 只能二选一。")
    if args.target_class is not None:
        target_class = int(args.target_class)
    elif args.target_label_raw is not None:
        target_class = int(args.target_label_raw) - 1
    else:
        raise ValueError("必须提供 `--target_class` 或 `--target_label_raw`。")

    if target_class < 0 or target_class >= NUM_CLASSES:
        raise ValueError(f"目标类别越界: {target_class}，应在 [0, {NUM_CLASSES - 1}]。")
    return target_class


def load_tuev_class_samples(data_root: str, split: str, target_class: int):
    split_dir = os.path.join(data_root, split)
    if not os.path.isdir(split_dir):
        raise FileNotFoundError(f"未找到目录: {split_dir}")

    file_paths = sorted(glob(os.path.join(split_dir, "*.pkl")))
    samples = []
    source_files = []

    for file_path in file_paths:
        with open(file_path, "rb") as f:
            obj = pickle.load(f)
        signal = np.asarray(obj["signal"], dtype=np.float32)
        label_raw = int(obj["label"])
        label_zero_based = label_raw - 1

        if label_zero_based != target_class:
            continue
        if signal.shape != (TUEV_CHANNELS, TUEV_LENGTH):
            continue

        samples.append(signal)
        source_files.append(file_path)

    if not samples:
        raise ValueError(f"在 {split_dir} 中没有找到类别 {target_class} 的有效样本。")

    return np.stack(samples, axis=0), source_files


def adapt_tuev_to_model_format(samples_16_1000: torch.Tensor) -> torch.Tensor:
    """
    将 TUEV 原始格式 (B, 16, 1000) 适配到老版 EEGDM 预训练格式 (B, 19, 6000)。
    策略与旧生成脚本保持一致，尽量简单可复现：
    1. 通道维：重复已有通道并截断到 19
    2. 时间维：重复 6 次，从 1000 扩展到 6000
    """
    if samples_16_1000.ndim != 3 or samples_16_1000.shape[1:] != (TUEV_CHANNELS, TUEV_LENGTH):
        raise ValueError(f"期望输入形状为 (B, {TUEV_CHANNELS}, {TUEV_LENGTH})，实际为 {tuple(samples_16_1000.shape)}")

    samples_19_1000 = samples_16_1000.repeat(1, 2, 1)[:, :MODEL_CHANNELS, :]
    samples_19_6000 = samples_19_1000.repeat(1, 1, MODEL_LENGTH // TUEV_LENGTH)
    return samples_19_6000


def adapt_model_to_tuev_format(samples_19_6000: torch.Tensor) -> torch.Tensor:
    """
    将老版 EEGDM 输出格式 (B, 19, 6000) 还原到 TUEV 格式 (B, 16, 1000)。
    这里采用与旧脚本同风格的简单裁剪策略：
    1. 取前 16 个通道
    2. 每个 1000 长度块求平均，得到 1000 点
    """
    if samples_19_6000.ndim != 3 or samples_19_6000.shape[1:] != (MODEL_CHANNELS, MODEL_LENGTH):
        raise ValueError(f"期望输入形状为 (B, {MODEL_CHANNELS}, {MODEL_LENGTH})，实际为 {tuple(samples_19_6000.shape)}")

    samples_16_6000 = samples_19_6000[:, :TUEV_CHANNELS, :]
    samples_16_1000 = samples_16_6000.reshape(samples_16_6000.shape[0], TUEV_CHANNELS, TUEV_LENGTH, MODEL_LENGTH // TUEV_LENGTH).mean(dim=-1)
    return samples_16_1000


def load_model_and_diffusion(ckpt_path: str, num_sampling_steps: int, device: torch.device):
    model = EEG_DiT_models["EEG_DiT_large"](
        input_size=MODEL_LENGTH,
        in_channels=MODEL_CHANNELS,
        segment_size=SEGMENT_SIZE,
        Encoder_type="EEG_ViT_large",
    ).to(device)

    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    state_dict = checkpoint.get("ema_model", checkpoint.get("model", checkpoint))
    model.load_state_dict(state_dict, strict=False)
    model.eval()

    diffusion = create_diffusion(str(num_sampling_steps))
    pca_encoder = PCAEmbedder(segment_size=SEGMENT_SIZE, num_components=PCA_COMPONENTS, hidden_size=512)
    return model, diffusion, pca_encoder


def generate_tuev_samples(
    model,
    diffusion,
    pca_encoder,
    real_samples: np.ndarray,
    num_generate: int,
    guidance_scale: float,
    device: torch.device,
    batch_size: int,
):
    model.eval()
    real_samples_tensor = torch.tensor(real_samples, dtype=torch.float32, device=device)
    generated = []

    num_batches = math.ceil(num_generate / batch_size)
    with torch.no_grad():
        for batch_idx in tqdm(range(num_batches), desc="Generating"):
            current_batch_size = min(batch_size, num_generate - len(generated))
            if current_batch_size <= 0:
                break

            cond_idx = np.random.choice(len(real_samples_tensor), size=current_batch_size, replace=True)
            selected_conditions_raw = real_samples_tensor[cond_idx]
            selected_conditions = adapt_tuev_to_model_format(selected_conditions_raw)

            x_latent_ref, pca_models_ref, scalers_ref = pca_encoder.batch_pca_encoder(selected_conditions)
            x_latent_ref = x_latent_ref.to(device)
            z = torch.randn_like(x_latent_ref, device=device)

            y1, y2 = random_augmentation(selected_conditions)
            y1 = y1.to(device)
            y2 = y2.to(device)
            y_comb = torch.cat((selected_conditions, y1, y2), dim=1)

            z_combined = torch.cat([z, z], dim=0)
            y_null = torch.zeros_like(y_comb)
            y_combined = torch.cat([y_comb, y_null], dim=0)
            model_kwargs = dict(y=y_combined, cfg_scale=guidance_scale)

            samples = diffusion.p_sample_loop(
                model.forward_with_cfg,
                z_combined.shape,
                z_combined,
                clip_denoised=False,
                model_kwargs=model_kwargs,
                progress=False,
                device=device,
            )
            samples = samples[:current_batch_size]

            x_hat = pca_encoder.batch_inv_pca_decoder(
                samples,
                pca_models_ref,
                scalers_ref,
                MODEL_LENGTH,
                MODEL_CHANNELS,
            )
            x_hat = adapt_model_to_tuev_format(x_hat)
            x_hat = x_hat.detach().cpu().numpy().astype(np.float32)

            for i in range(current_batch_size):
                sample = x_hat[i]
                if np.isnan(sample).any() or np.isinf(sample).any():
                    continue
                generated.append(sample)

    return generated[:num_generate]


def save_generated_samples(
    generated_samples,
    output_dir: str,
    target_class: int,
    source_files,
    file_prefix: str,
):
    os.makedirs(output_dir, exist_ok=True)
    saved_paths = []
    label_raw = target_class + 1

    for idx, signal in enumerate(generated_samples):
        source_name = os.path.splitext(os.path.basename(source_files[idx % len(source_files)]))[0]
        file_name = f"{file_prefix}_class{target_class}_from_{source_name}_{idx:06d}.pkl"
        output_path = os.path.join(output_dir, file_name)
        payload = {
            "signal": signal.astype(np.float32),
            "label": label_raw,
            "synthetic": True,
            "source_file": source_files[idx % len(source_files)],
            "target_class_zero_based": target_class,
        }
        with open(output_path, "wb") as f:
            pickle.dump(payload, f)
        saved_paths.append(output_path)

    return saved_paths


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"Using device: {device}")

    set_seed(args.seed)
    target_class = resolve_target_class(args)
    print(f"Target class (zero-based): {target_class}")

    real_samples, source_files = load_tuev_class_samples(args.data_root, args.split, target_class)
    print(f"Loaded {len(real_samples)} real samples from {args.split} for class {target_class}")

    model, diffusion, pca_encoder = load_model_and_diffusion(args.ckpt, args.num_sampling_steps, device)
    print(f"Loaded checkpoint: {args.ckpt}")

    generated_samples = generate_tuev_samples(
        model=model,
        diffusion=diffusion,
        pca_encoder=pca_encoder,
        real_samples=real_samples,
        num_generate=args.num_generate,
        guidance_scale=args.guidance_scale,
        device=device,
        batch_size=args.batch_size,
    )
    print(f"Generated {len(generated_samples)} synthetic samples")

    if not generated_samples:
        raise RuntimeError("没有成功生成任何样本。")

    saved_paths = save_generated_samples(
        generated_samples=generated_samples,
        output_dir=args.output_dir,
        target_class=target_class,
        source_files=source_files,
        file_prefix=args.file_prefix,
    )
    print(f"Saved {len(saved_paths)} files to: {args.output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate TUEV synthetic samples for a target class.")
    parser.add_argument("--ckpt", type=str, required=True, help="EEGDM checkpoint path.")
    parser.add_argument("--data_root", type=str, required=True, help="TUEV root containing processed_train/processed_eval.")
    parser.add_argument("--split", type=str, default="processed_train", choices=["processed_train", "processed_eval"], help="Source split for conditional samples.")
    parser.add_argument("--target_class", type=int, default=None, help="Zero-based target class in [0, 5].")
    parser.add_argument("--target_label_raw", type=int, default=None, help="Raw label in original TUEV pkl format [1, 6].")
    parser.add_argument("--num_generate", type=int, required=True, help="Number of synthetic samples to generate.")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save generated .pkl files.")
    parser.add_argument("--guidance_scale", type=float, default=2.0, help="Classifier-free guidance scale.")
    parser.add_argument("--num_sampling_steps", type=int, default=250, help="Diffusion sampling steps.")
    parser.add_argument("--batch_size", type=int, default=8, help="Generation batch size.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--file_prefix", type=str, default="synthetic_tuev", help="Output filename prefix.")
    parser.add_argument("--cpu", action="store_true", help="Force CPU inference.")
    args = parser.parse_args()
    main(args)
