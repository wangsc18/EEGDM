"""
生成式数据增强脚本 - CL-Drive数据集
基于预训练的EEGDM模型生成伪EEG数据

方案A：等比例增强（每类生成100%数量的伪数据）
方案B：平衡化增强（将Low和High生成至与Medium相同的样本数）
"""

import os
import sys

# 添加项目根目录到Python路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
import argparse
from collections import defaultdict
import pandas as pd
from scipy.signal import resample
from sklearn.preprocessing import StandardScaler

# 导入必要的模块
from model import EEG_DiT_models, PCAEmbedder
from diffusion import create_diffusion
from Augmentation import random_augmentation
from preprocessing_cldrive import load_eeg_data, load_labels, segment_eeg_data, normalize_eeg


def load_subject_data(eeg_dir, labels_dir, subject_id):
    """
    加载单个被试者的所有数据
    
    Args:
        eeg_dir: EEG数据目录
        labels_dir: 标签目录
        subject_id: 被试者ID
    
    Returns:
        samples: list of (4, 2000) arrays
        labels: list of int (0=Low, 1=Medium, 2=High)
    """
    subject_dir = os.path.join(eeg_dir, str(subject_id))
    label_file = os.path.join(labels_dir, f"{subject_id}.csv")
    
    if not os.path.exists(label_file):
        return [], []
    
    samples = []
    labels = []
    
    # 处理每个level（1-9）
    for level in range(1, 10):
        eeg_file = os.path.join(subject_dir, f"eeg_data_level_{level}.csv")
        
        if not os.path.exists(eeg_file):
            continue
        
        # 加载EEG数据
        eeg_data = load_eeg_data(eeg_file, original_fs=256, target_fs=200)
        
        # 加载标签
        level_labels = load_labels(label_file, level)
        if level_labels is None:
            continue
        
        # 分割成18个10秒片段（下采样到200Hz后，10秒=2000时间点）
        segments = segment_eeg_data(eeg_data, segment_length=2000, num_segments=18)
        
        # 处理每个片段
        for seg_idx, segment in enumerate(segments):
            if seg_idx >= len(level_labels):
                break
            label = level_labels[seg_idx]
            
            # 跳过无效标签
            if label == -1:
                continue
            
            # 归一化
            segment_normalized = normalize_eeg(segment)
            
            samples.append(segment_normalized)
            labels.append(label)
    
    return samples, labels


def extract_features_with_encoder(encoder, data_batch, device):
    """
    使用Encoder提取特征
    
    Args:
        encoder: EEG_ViT编码器
        data_batch: (B, 4, 2000) tensor
        device: 设备
    
    Returns:
        features: (B, hidden_size) tensor
    """
    encoder.eval()
    with torch.no_grad():
        # 将数据移到设备
        data_batch = data_batch.to(device)
        # 提取特征
        features = encoder(data_batch)  # (B, hidden_size)
    return features


def generate_samples(
    model, 
    encoder, 
    diffusion, 
    pca_encoder,
    condition_features, 
    num_samples,
    guidance_scale=2.0,
    num_sampling_steps=250,
    device='cuda',
    batch_size=8
):
    """
    使用扩散模型生成伪数据
    
    Args:
        model: EEG_DiT模型
        encoder: PCA编码器
        diffusion: 扩散模型
        pca_encoder: PCA编码器
        condition_features: 条件特征 (N, hidden_size)
        num_samples: 要生成的样本数
        guidance_scale: classifier-free guidance scale
        num_sampling_steps: 采样步数
        device: 设备
        batch_size: 批次大小
    
    Returns:
        generated_data: (num_samples, 4, 2000) tensor
    """
    model.eval()
    
    # 确定输入维度（从模型配置获取）
    input_size = model.input_size  # 6000 for pretrained model
    in_channels = model.in_channels  # 19 for pretrained model
    segment_size = model.segment_size  # 200
    
    # 但是生成的数据应该是CL-Drive格式：4通道，2000时间点
    target_channels = 4
    target_length = 2000
    
    generated_samples = []
    
    # 计算需要生成的批次
    num_batches = (num_samples + batch_size - 1) // batch_size
    
    with torch.no_grad():
        for batch_idx in tqdm(range(num_batches), desc="生成批次"):
            # 确定当前批次的样本数
            current_batch_size = min(batch_size, num_samples - len(generated_samples))
            
            # 随机选择条件特征
            condition_indices = np.random.choice(
                len(condition_features), 
                size=current_batch_size, 
                replace=True
            )
            selected_conditions = condition_features[condition_indices]  # (B, hidden_size)
            
            # 将条件特征扩展为模型期望的格式
            # 模型期望y是 (B, in_channels*3, input_size)
            # 我们需要创建一个虚拟的y，但实际使用条件特征
            # 注意：这里我们需要适配模型的实际输入要求
            
            # 创建随机噪声（PCA空间）
            # 计算PCA空间的维度
            num_segments = input_size // segment_size
            pca_latent_shape = (current_batch_size, in_channels * num_segments, pca_encoder.num_components)
            z = torch.randn(pca_latent_shape, device=device)
            
            # 准备条件输入
            # 模型期望y是原始信号格式，但我们需要使用条件特征
            # 创建一个虚拟的y（使用条件特征生成）
            # 这里我们需要将条件特征转换为模型期望的格式
            
            # 简化方案：使用条件特征的平均值创建虚拟y
            # 但更好的方法是直接使用条件特征作为y_embedder的输入
            # 我们需要修改模型调用方式
            
            # 由于模型结构限制，我们需要创建符合模型输入格式的条件
            # 创建一个虚拟的y输入（会被y_embedder处理）
            dummy_y = torch.zeros(current_batch_size, in_channels, input_size, device=device)
            
            # 使用classifier-free guidance
            z_combined = torch.cat([z, z], dim=0)  # (2B, ...)
            y_null = torch.zeros_like(dummy_y).to(device)
            y_combined = torch.cat([dummy_y, y_null], dim=0)  # (2B, C, L)
            
            # 应用增强
            y1, y2 = random_augmentation(dummy_y)
            y1, y2 = y1.to(device), y2.to(device)
            y_comb = torch.cat((dummy_y, y1, y2), dim=1)  # (B, C*3, L)
            y_comb_null = torch.zeros_like(y_comb)
            y_combined = torch.cat([y_comb, y_comb_null], dim=0)  # (2B, C*3, L)
            
            model_kwargs = dict(y=y_combined, cfg_scale=guidance_scale)
            
            # 生成样本
            samples = diffusion.p_sample_loop(
                model.forward_with_cfg,
                z_combined.shape,
                z_combined,
                clip_denoised=False,
                model_kwargs=model_kwargs,
                progress=False,
                device=device
            )
            
            # 分离条件和非条件样本
            samples = samples[:current_batch_size]  # 只取条件样本
            
            # 解码PCA特征回到原始空间
            # 注意：这里我们需要适配到CL-Drive的格式
            # 由于预训练模型是19通道6000时间点，我们需要适配
            
            # 简化处理：直接使用PCA解码，然后裁剪/适配到4通道2000时间点
            # 但这需要正确的PCA模型和scaler
            
            # 临时方案：生成后需要适配维度
            # 这里我们先生成，然后在后处理中适配
            
            generated_samples.append(samples.cpu())
    
    # 合并所有生成的样本
    if generated_samples:
        all_samples = torch.cat(generated_samples, dim=0)
        # 注意：这里生成的样本还需要进一步处理以适配CL-Drive格式
        # 暂时返回，后续需要适配
        return all_samples
    
    return torch.tensor([])


def adapt_cldrive_to_model_format(samples_4_2000):
    """
    将CL-Drive格式(4通道, 2000时间点)适配到模型期望格式(19通道, 6000时间点)
    
    Args:
        samples_4_2000: (N, 4, 2000) tensor
    
    Returns:
        samples_19_6000: (N, 19, 6000) tensor
    """
    N, C_orig, T_orig = samples_4_2000.shape
    C_target = 19
    T_target = 6000
    
    # 通道适配：重复前4个通道到19通道
    # 策略：前4个通道使用原始数据，其余通道使用前4个通道的重复
    samples_19_2000 = samples_4_2000.repeat(1, 5, 1)[:, :C_target, :]  # (N, 19, 2000)
    
    # 时间适配：重复3次到6000时间点
    samples_19_6000 = samples_19_2000.repeat(1, 1, 3)  # (N, 19, 6000)
    
    return samples_19_6000


def adapt_model_to_cldrive_format(samples_19_6000):
    """
    将模型生成格式(19通道, 6000时间点)适配回CL-Drive格式(4通道, 2000时间点)
    
    Args:
        samples_19_6000: (N, 19, 6000) tensor
    
    Returns:
        samples_4_2000: (N, 4, 2000) tensor
    """
    N, C_model, T_model = samples_19_6000.shape
    C_target = 4
    T_target = 2000
    
    # 取前4个通道
    samples_4_6000 = samples_19_6000[:, :C_target, :]  # (N, 4, 6000)
    
    # 取前2000个时间点（或平均下采样）
    samples_4_2000 = samples_4_6000[:, :, :T_target]  # (N, 4, 2000)
    
    return samples_4_2000


def generate_with_condition_sampling(
    model,
    encoder,
    diffusion,
    pca_encoder,
    real_samples,
    real_labels,
    num_generate,
    guidance_scale=2.0,
    device='cuda',
    batch_size=8
):
    """
    使用真实样本作为条件生成伪数据
    
    Args:
        model: EEG_DiT模型
        encoder: EEG_ViT编码器（用于提取条件特征）
        diffusion: 扩散模型
        pca_encoder: PCA编码器
        real_samples: 真实样本 (N, 4, 2000) numpy array
        real_labels: 真实标签 list
        num_generate: 每个类别要生成的数量 dict {0: n, 1: n, 2: n}
        guidance_scale: classifier-free guidance scale
        device: 设备
        batch_size: 批次大小
    
    Returns:
        generated_data: list of (4, 2000) arrays
        generated_labels: list of int
    """
    model.eval()
    encoder.eval()
    
    # 转换为tensor
    if isinstance(real_samples, list):
        real_samples = np.array(real_samples)
    if isinstance(real_samples, np.ndarray):
        real_samples = torch.tensor(real_samples, dtype=torch.float32)
    
    real_samples = real_samples.to(device)  # (N, 4, 2000)
    
    generated_data = []
    generated_labels = []
    
    # 模型配置
    model_input_size = 6000
    model_in_channels = 19
    segment_size = 200
    num_segments = model_input_size // segment_size  # 30
    
    # 按类别生成
    for label in [0, 1, 2]:  # Low, Medium, High
        label_mask = np.array(real_labels) == label
        if not label_mask.any():
            continue
        
        label_samples = real_samples[label_mask]  # (M, 4, 2000)
        num_label_samples = len(label_samples)
        num_to_generate = num_generate[label]
        
        if num_to_generate == 0:
            continue
        
        print(f"\n生成类别 {label} (原始样本数: {num_label_samples}, 目标生成数: {num_to_generate})")
        
        # 适配到模型格式
        adapted_samples = adapt_cldrive_to_model_format(label_samples)  # (M, 19, 6000)
        
        # 提取条件特征（使用Encoder）
        # 注意：Encoder期望的输入格式需要确认
        # 这里我们直接使用adapted_samples作为条件输入y
        
        # 为当前类别初始化生成列表
        label_generated_data = []
        label_generated_labels = []
        
        # 生成批次 - 使用while循环确保生成足够的样本
        max_attempts = (num_to_generate + batch_size - 1) // batch_size * 3  # 允许最多3倍的尝试次数
        attempt = 0
        
        with tqdm(total=num_to_generate, desc=f"生成类别{label}") as pbar:
            while len(label_generated_data) < num_to_generate and attempt < max_attempts:
                attempt += 1
                current_batch_size = min(batch_size, num_to_generate - len(label_generated_data))
                
                # 检查批次大小是否有效
                if current_batch_size <= 0:
                    break
                
                # 检查是否有可用的条件样本
                if num_label_samples <= 0:
                    print(f"警告: 类别 {label} 没有可用的条件样本，跳过")
                    break

                # 随机选择条件样本
                condition_indices = np.random.choice(
                    num_label_samples,
                    size=current_batch_size,
                    replace=True
                )
                selected_conditions = adapted_samples[condition_indices]  # (B, 19, 6000)

                # 检查是否有有效样本
                if len(selected_conditions) == 0:
                    print(f"警告: 批次大小为0，重试...")
                    continue

                try:
                    x_latent_ref, pca_models_ref, scalers_ref = pca_encoder.batch_pca_encoder(selected_conditions)
                    if len(pca_models_ref) == 0 or len(scalers_ref) == 0:
                        print(f"警告: PCA编码返回空结果，重试...")
                        continue
                except (ValueError, IndexError) as e:
                    print(f"警告: PCA编码失败: {e}，重试...")
                    continue

                # 创建随机噪声（PCA潜在空间）
                z = torch.randn_like(x_latent_ref).to(device)  # (B, 19*30, 20)

                # 准备条件输入y（原始信号+增强信号）
                try:
                    y1, y2 = random_augmentation(selected_conditions)
                    y1, y2 = y1.to(device), y2.to(device)
                    y_comb = torch.cat((selected_conditions, y1, y2), dim=1)  # (B, 57, 6000)
                except Exception as e:
                    print(f"警告: 数据增强失败: {e}，重试...")
                    continue

                # Classifier-free guidance
                z_combined = torch.cat([z, z], dim=0)  # (2B, ...)
                y_null = torch.zeros_like(y_comb)
                y_combined = torch.cat([y_comb, y_null], dim=0)  # (2B, 57, 6000)

                model_kwargs = dict(y=y_combined, cfg_scale=guidance_scale)

                # 生成
                try:
                    samples = diffusion.p_sample_loop(
                        model.forward_with_cfg,
                        z_combined.shape,
                        z_combined,
                        clip_denoised=False,
                        model_kwargs=model_kwargs,
                        progress=False,
                        device=device
                    )
                except Exception as e:
                    print(f"警告: 扩散模型生成失败: {e}，重试...")
                    continue

                # 只取条件样本（前一半）
                samples = samples[:current_batch_size]  # (B, 19*30, 20)

                # PCA解码回原始空间
                try:
                    x_hat = pca_encoder.batch_inv_pca_decoder(
                        samples,
                        pca_models_ref,
                        scalers_ref,
                        model_input_size,
                        model_in_channels
                    )  # (B, 19, 6000)
                except Exception as e:
                    print(f"警告: PCA解码失败: {e}，重试...")
                    continue

                # 适配回CL-Drive格式
                x_hat_cldrive = adapt_model_to_cldrive_format(x_hat)  # (B, 4, 2000)

                if np.isnan(x_hat_cldrive.cpu().numpy()).any() or np.isinf(x_hat_cldrive.cpu().numpy()).any():
                    print(f"警告: 生成的数据包含NaN或Inf，重试...")
                    continue

                for i in range(current_batch_size):
                    label_generated_data.append(x_hat_cldrive[i].cpu().numpy())
                    label_generated_labels.append(label)

                pbar.update(current_batch_size)

            # 检查是否生成了足够的样本
            if len(label_generated_data) < num_to_generate:
                print(f"警告: 类别 {label} 只生成了 {len(label_generated_data)}/{num_to_generate} 个样本")
            
            # 将当前类别的生成样本添加到总列表
            generated_data.extend(label_generated_data)
            generated_labels.extend(label_generated_labels)
    
    return generated_data, generated_labels


def main(args):
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 设置随机种子
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    # 创建输出目录
    os.makedirs(args.output_dir_A, exist_ok=True)
    os.makedirs(args.output_dir_B, exist_ok=True)
    
    # 加载预训练模型
    print(f"\n加载预训练模型: {args.ckpt}")
    model = EEG_DiT_models['EEG_DiT_large'](
        input_size=6000,
        in_channels=19,
        segment_size=200,
        Encoder_type='EEG_ViT_large'
    )
    state_dict = torch.load(args.ckpt, map_location=device, weights_only=False)['model']
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    
    # 获取Encoder
    encoder = model.y_embedder.vit_encoder
    encoder.eval()
    
    # 创建扩散模型
    diffusion = create_diffusion(str(args.num_sampling_steps))
    
    print(f"模型加载完成")
    
    # 获取所有被试者ID
    eeg_dir = args.eeg_dir
    labels_dir = args.labels_dir
    
    subject_dirs = [d for d in os.listdir(eeg_dir) if os.path.isdir(os.path.join(eeg_dir, d))]
    subject_ids = sorted([int(sid) for sid in subject_dirs])
    
    print(f"\n找到 {len(subject_ids)} 个被试者: {subject_ids}")
    
    # 处理每个被试者
    for subject_id in tqdm(subject_ids, desc="处理被试者"):
        print(f"\n{'='*60}")
        print(f"处理被试者 {subject_id}")
        
        # 加载被试者数据
        samples, labels = load_subject_data(eeg_dir, labels_dir, subject_id)
        
        if len(samples) == 0:
            print(f"警告: 被试者 {subject_id} 没有有效数据，跳过")
            continue
        
        # 转换为numpy数组
        samples = np.array(samples)  # (N, 4, 2000)
        labels = np.array(labels)  # (N,)
        
        # 统计各类别样本数
        class_counts = np.bincount(labels, minlength=3)
        print(f"  原始样本数: Low={class_counts[0]}, Medium={class_counts[1]}, High={class_counts[2]}")
        
        # 方案A：等比例增强（每类生成100%数量）
        num_generate_A = {
            0: class_counts[0],  # Low: 100%
            1: class_counts[1],  # Medium: 100%
            2: class_counts[2]   # High: 100%
        }
        
        # 方案B：平衡化增强
        # 找到样本数量最大的类别
        max_count = max(class_counts)
        max_class_idx = np.argmax(class_counts)
        
        # 保持最大类别不变，将其他两类生成至最大数量
        num_generate_B = {
            0: max(0, max_count - class_counts[0]) if max_class_idx != 0 else 0,  # Low: 补充到最大数量
            1: max(0, max_count - class_counts[1]) if max_class_idx != 1 else 0,  # Medium: 补充到最大数量
            2: max(0, max_count - class_counts[2]) if max_class_idx != 2 else 0   # High: 补充到最大数量
        }
        
        print(f"  方案A生成数: Low={num_generate_A[0]}, Medium={num_generate_A[1]}, High={num_generate_A[2]}")
        print(f"  方案B生成数: Low={num_generate_B[0]}, Medium={num_generate_B[1]}, High={num_generate_B[2]} (最大类别: {['Low', 'Medium', 'High'][max_class_idx]}={max_count})")
        
        # 创建PCA编码器
        pca_encoder = PCAEmbedder(segment_size=200, num_components=20, hidden_size=768)
        
        # 将样本转换为tensor
        samples_tensor = torch.tensor(samples, dtype=torch.float32)
        
        # 生成方案A的数据
        if sum(num_generate_A.values()) > 0:
            print(f"\n生成方案A数据...")
            synthetic_A_data, synthetic_A_labels = generate_with_condition_sampling(
                model=model,
                encoder=encoder,
                diffusion=diffusion,
                pca_encoder=pca_encoder,
                real_samples=samples,
                real_labels=labels.tolist(),
                num_generate=num_generate_A,
                guidance_scale=args.guidance_scale,
                device=device,
                batch_size=args.batch_size
            )
            
            # 保存方案A
            if len(synthetic_A_data) > 0:
                synthetic_A_tensor = torch.stack([torch.tensor(d, dtype=torch.float32) for d in synthetic_A_data])
                synthetic_A_labels_tensor = torch.tensor(synthetic_A_labels, dtype=torch.long)
                
                save_path_A = os.path.join(args.output_dir_A, f"sub_{subject_id:04d}_A.pt")
                torch.save({
                    'data': synthetic_A_tensor,
                    'label': synthetic_A_labels_tensor
                }, save_path_A)
                print(f"  方案A已保存: {save_path_A} (样本数: {len(synthetic_A_data)})")
        
        # 生成方案B的数据
        if sum(num_generate_B.values()) > 0:
            print(f"\n生成方案B数据...")
            synthetic_B_data, synthetic_B_labels = generate_with_condition_sampling(
                model=model,
                encoder=encoder,
                diffusion=diffusion,
                pca_encoder=pca_encoder,
                real_samples=samples,
                real_labels=labels.tolist(),
                num_generate=num_generate_B,
                guidance_scale=args.guidance_scale,
                device=device,
                batch_size=args.batch_size
            )
            
            # 保存方案B
            if len(synthetic_B_data) > 0:
                synthetic_B_tensor = torch.stack([torch.tensor(d, dtype=torch.float32) for d in synthetic_B_data])
                synthetic_B_labels_tensor = torch.tensor(synthetic_B_labels, dtype=torch.long)
                
                save_path_B = os.path.join(args.output_dir_B, f"sub_{subject_id:04d}_B.pt")
                torch.save({
                    'data': synthetic_B_tensor,
                    'label': synthetic_B_labels_tensor
                }, save_path_B)
                print(f"  方案B已保存: {save_path_B} (样本数: {len(synthetic_B_data)})")
        
        # 打印统计信息
        print(f"\n被试者 {subject_id} 统计:")
        print(f"  原始: Low={class_counts[0]}, Medium={class_counts[1]}, High={class_counts[2]}")
        if 'synthetic_A_data' in locals() and len(synthetic_A_data) > 0:
            a_counts = np.bincount(synthetic_A_labels, minlength=3)
            print(f"  方案A生成: Low={a_counts[0]}, Medium={a_counts[1]}, High={a_counts[2]}")
            print(f"  方案A总计: {len(synthetic_A_data)} 个样本")
        if 'synthetic_B_data' in locals() and len(synthetic_B_data) > 0:
            b_counts = np.bincount(synthetic_B_labels, minlength=3)
            print(f"  方案B生成: Low={b_counts[0]}, Medium={b_counts[1]}, High={b_counts[2]}")
            print(f"  方案B总计: {len(synthetic_B_data)} 个样本")
    
    print(f"\n{'='*60}")
    print("生成完成！")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='生成式数据增强 - CL-Drive数据集')
    parser.add_argument('--ckpt', type=str, required=True, help='预训练模型路径')
    parser.add_argument('--eeg_dir', type=str, default='/data3/liutong/data/CL-Drive/EEG', help='EEG数据目录')
    parser.add_argument('--labels_dir', type=str, default='/data3/liutong/data/CL-Drive/Labels', help='标签目录')
    parser.add_argument('--output_dir_A', type=str, default='data/synthetic_A', help='方案A输出目录')
    parser.add_argument('--output_dir_B', type=str, default='data/synthetic_B', help='方案B输出目录')
    parser.add_argument('--num_sampling_steps', type=int, default=250, help='扩散模型采样步数')
    parser.add_argument('--guidance_scale', type=float, default=2.0, help='Classifier-free guidance scale')
    parser.add_argument('--batch_size', type=int, default=8, help='生成批次大小')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    
    args = parser.parse_args()
    main(args)
