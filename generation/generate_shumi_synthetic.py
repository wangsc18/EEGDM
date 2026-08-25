"""
SHU-MI数据集全量生成式数据增强脚本
基于预训练的EEGDM模型生成伪EEG数据

全量生成：遍历所有25个受试者（Subject 1-25）
方案A：等比例增强（每类生成100%数量的伪数据，1:1）
为每个受试者的每类样本执行1:1等比例扩充
使用隐变量z作为条件生成伪样本
"""

import os
import sys

# 添加项目根目录到Python路径
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '../..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm
import argparse
import pandas as pd
import mne
from scipy.signal import resample
from sklearn.preprocessing import StandardScaler

# 导入必要的模块
from model import EEG_DiT_models, PCAEmbedder
from diffusion import create_diffusion
from Augmentation import random_augmentation


def load_shumi_subject_data(eeg_dir, events_dir, subject_id):
    """
    加载单个被试者的所有数据（SHU-MI格式）
    
    Args:
        eeg_dir: EEG数据目录（包含EDF文件）
        events_dir: 事件目录（包含TSV文件）
        subject_id: 被试者ID（如1, 2, ..., 25）
    
    Returns:
        samples: list of (32, 1000) arrays - 原始格式：32通道，1000时间点（4秒×250Hz）
        labels: list of int (0=左手, 1=右手)
    """
    samples = []
    labels = []
    
    # 遍历所有session（1-5）
    for ses_id in range(1, 6):
        # 构建文件路径
        edf_filename = f"sub-{subject_id:03d}_ses-{ses_id:02d}_task_motorimagery_eeg.edf"
        tsv_filename = f"sub-{subject_id:03d}_ses-{ses_id:02d}_task_motorimagery_events.tsv"
        
        edf_path = os.path.join(eeg_dir, edf_filename)
        tsv_path = os.path.join(events_dir, tsv_filename)
        
        # 检查文件是否存在
        if not os.path.exists(edf_path) or not os.path.exists(tsv_path):
            continue
        
        # 读取EDF文件
        try:
            raw = mne.io.read_raw_edf(edf_path, preload=True, verbose='ERROR')
        except Exception as e:
            print(f"警告: 无法读取 {edf_path}: {e}")
            continue
        
        # 获取数据（32通道，250Hz）
        eeg_data = raw.get_data(units='uV')  # (32, T)
        sfreq = raw.info['sfreq']  # 250 Hz
        
        # 读取事件文件
        try:
            # 先尝试读取第一行，判断是否有表头
            with open(tsv_path, 'r') as f:
                first_line = f.readline().strip()
                # 检查第一行是否包含列名关键词
                has_header = any(keyword in first_line.lower() for keyword in ['onset', 'sample', 'duration', 'value', 'trial_type'])
            
            if has_header:
                events_df = pd.read_csv(tsv_path, sep='\t', skipinitialspace=True)
                # 去除列名中的空格
                events_df.columns = events_df.columns.str.strip()
            else:
                # 没有表头，手动指定列名
                events_df = pd.read_csv(tsv_path, sep='\t', skipinitialspace=True, 
                                       names=['onset', 'duration', 'trial_type', 'response_time', 'sample', 'value'],
                                       header=None)
        except Exception as e:
            print(f"警告: 无法读取 {tsv_path}: {e}")
            continue
        
        # 检查必要的列是否存在
        required_cols = ['sample', 'duration', 'value']
        if not all(col in events_df.columns for col in required_cols):
            print(f"警告: {tsv_path} 缺少必要的列，可用列: {events_df.columns.tolist()}")
            continue
        
        # 提取每个trial
        for _, row in events_df.iterrows():
            try:
                sample_idx = int(float(row['sample']))
                duration = int(float(row['duration']))
                value = float(row['value'])
            except (ValueError, KeyError) as e:
                continue
            
            # 检查索引是否有效
            if sample_idx + duration > eeg_data.shape[1]:
                continue
            
            # 提取trial数据
            trial_data = eeg_data[:, sample_idx:sample_idx+duration]  # (32, 1000)
            
            # 转换为标签：1.00 -> 0 (左手), 2.00 -> 1 (右手)
            if value == 1.0:
                label = 0  # 左手
            elif value == 2.0:
                label = 1  # 右手
            else:
                continue
            
            samples.append(trial_data)
            labels.append(label)
    
    return samples, labels


def adapt_shumi_to_model_format(samples_32_1000):
    """
    将SHU-MI格式的数据适配到模型输入格式
    
    Args:
        samples_32_1000: (N, 32, 1000) numpy array - SHU-MI原始格式
    
    Returns:
        samples_19_6000: (N, 19, 6000) torch tensor - 模型输入格式
    """
    if isinstance(samples_32_1000, torch.Tensor):
        samples_32_1000 = samples_32_1000.cpu().numpy()
    
    samples_np = np.array(samples_32_1000)  # (N, 32, 1000)
    N = samples_np.shape[0]
    
    # 模型期望格式：19通道，6000时间点（200Hz采样率）
    C_target = 19
    T_target = 6000
    
    samples_adapted = []
    for i in range(N):
        sample = samples_np[i]  # (32, 1000)
        
        # 1. 重采样：250Hz -> 200Hz
        # 目标长度 = 1000 * (200/250) = 800
        sample_800 = resample(sample, 800, axis=1)  # (32, 800)
        
        # 2. 选择前19个通道
        sample_19_800 = sample_800[:C_target, :]  # (19, 800)
        
        # 3. 扩展到6000时间点（通过重复填充）
        repeat_times = int(np.ceil(T_target / sample_19_800.shape[1]))
        sample_19_6000 = np.tile(sample_19_800, (1, repeat_times))[:, :T_target]  # (19, 6000)
        
        samples_adapted.append(sample_19_6000)
    
    samples_19_6000 = np.stack(samples_adapted)
    return torch.tensor(samples_19_6000, dtype=torch.float32)


def adapt_model_to_shumi_format(samples_19_6000):
    """
    将模型输出格式适配回SHU-MI格式
    
    Args:
        samples_19_6000: (N, 19, 6000) torch tensor - 模型输出格式
    
    Returns:
        samples_32_1000: (N, 32, 1000) torch tensor - SHU-MI格式
    """
    if isinstance(samples_19_6000, torch.Tensor):
        samples_np = samples_19_6000.cpu().numpy()
    else:
        samples_np = np.array(samples_19_6000)
    
    N = samples_np.shape[0]
    C_target = 32
    T_target = 1000
    
    samples_adapted = []
    for i in range(N):
        sample = samples_np[i]  # (19, 6000)
        
        # 1. 取前800个时间点（对应200Hz下的4秒）
        sample_800 = sample[:, :800]  # (19, 800)
        
        # 2. 重采样：200Hz -> 250Hz
        # 目标长度 = 800 * (250/200) = 1000
        sample_1000 = resample(sample_800, T_target, axis=1)  # (19, 1000)
        
        # 3. 通道扩展：19通道 -> 32通道
        # 重复前19个通道到32通道
        repeat_times = int(np.ceil(C_target / sample_1000.shape[0]))
        sample_32 = np.tile(sample_1000, (repeat_times, 1))[:C_target, :]  # (32, 1000)
        
        samples_adapted.append(sample_32)
    
    samples_32_1000 = np.stack(samples_adapted)
    return torch.tensor(samples_32_1000, dtype=torch.float32)


def generate_with_latent_z(
    model,
    diffusion,
    pca_encoder,
    real_samples,
    real_labels,
    num_generate,
    guidance_scale=1.5,
    device='cuda',
    batch_size=8
):
    """
    使用真实样本的隐变量z作为条件生成伪数据
    
    Args:
        model: EEG_DiT模型
        diffusion: 扩散模型
        pca_encoder: PCA编码器
        real_samples: 真实样本 (N, 32, 1000) numpy array - SHU-MI原始格式
        real_labels: 真实标签 list (0=左手, 1=右手)
        num_generate: 每个类别要生成的数量 dict {0: n, 1: n}
        guidance_scale: classifier-free guidance scale
        device: 设备
        batch_size: 批次大小
    
    Returns:
        generated_data: list of (32, 1000) arrays - SHU-MI格式
        generated_labels: list of int
    """
    model.eval()
    
    # 转换为tensor
    if isinstance(real_samples, list):
        real_samples = np.array(real_samples)
    if isinstance(real_samples, np.ndarray):
        real_samples = torch.tensor(real_samples, dtype=torch.float32)
    
    # 适配到模型格式
    real_samples_model = adapt_shumi_to_model_format(real_samples)  # (N, 19, 6000)
    real_samples_model = real_samples_model.to(device)
    
    generated_data = []
    generated_labels = []
    
    # 模型配置
    model_input_size = 6000
    model_in_channels = 19
    segment_size = 200
    
    # 按类别生成
    for label in [0, 1]:  # 左手, 右手
        label_mask = np.array(real_labels) == label
        if not label_mask.any():
            continue
        
        label_samples = real_samples_model[label_mask]  # (M, 19, 6000)
        num_label_samples = len(label_samples)
        num_to_generate = num_generate[label]
        
        if num_to_generate == 0:
            continue
        
        print(f"\n生成类别 {label} ({'左手' if label == 0 else '右手'}) (原始样本数: {num_label_samples}, 目标生成数: {num_to_generate})")
        
        # 为当前类别初始化生成列表
        label_generated_data = []
        label_generated_labels = []
        
        # 生成批次
        max_attempts = (num_to_generate + batch_size - 1) // batch_size * 3
        attempt = 0
        
        with tqdm(total=num_to_generate, desc=f"生成类别{label}") as pbar:
            while len(label_generated_data) < num_to_generate and attempt < max_attempts:
                attempt += 1
                current_batch_size = min(batch_size, num_to_generate - len(label_generated_data))
                
                if current_batch_size <= 0:
                    break
                
                if num_label_samples <= 0:
                    print(f"警告: 类别 {label} 没有可用的条件样本，跳过")
                    break
                
                # 随机选择条件样本
                condition_indices = np.random.choice(
                    num_label_samples,
                    size=current_batch_size,
                    replace=True
                )
                selected_conditions = label_samples[condition_indices]  # (B, 19, 6000)
                
                # 提取隐变量z：对条件样本进行PCA编码
                # 使用原始样本的隐变量z作为条件生成伪样本
                try:
                    z, pca_models_ref, scalers_ref = pca_encoder.batch_pca_encoder(selected_conditions)
                    if len(pca_models_ref) == 0 or len(scalers_ref) == 0:
                        print(f"警告: PCA编码返回空结果，重试...")
                        continue
                    z = z.to(device)  # (B, 19*30, 20)
                except (ValueError, IndexError) as e:
                    print(f"警告: PCA编码失败: {e}，重试...")
                    continue
                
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
                
                # 适配回SHU-MI格式
                x_hat_shumi = adapt_model_to_shumi_format(x_hat)  # (B, 32, 1000)
                
                # 检查生成的数据是否有效
                if np.isnan(x_hat_shumi.cpu().numpy()).any() or np.isinf(x_hat_shumi.cpu().numpy()).any():
                    print(f"警告: 生成的数据包含NaN或Inf，重试...")
                    continue
                
                # 保存生成的样本
                for i in range(current_batch_size):
                    label_generated_data.append(x_hat_shumi[i].cpu().numpy())
                    label_generated_labels.append(label)
                
                # 更新进度条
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
    os.makedirs(args.output_dir, exist_ok=True)
    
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
    
    # 创建扩散模型
    diffusion = create_diffusion(str(args.num_sampling_steps))
    
    # 创建PCA编码器
    pca_encoder = PCAEmbedder(segment_size=200, num_components=20, hidden_size=768)
    
    print(f"模型加载完成")
    
    # 定义所有受试者（Subject 1-25）
    all_subject_ids = list(range(1, 26))
    
    print(f"\n全量生成：遍历所有25个受试者 (Subject 1-25)")
    print(f"输出目录: {args.output_dir}")
    
    # 处理每个受试者
    for subject_id in tqdm(all_subject_ids, desc="处理所有受试者"):
        print(f"\n{'='*60}")
        print(f"处理受试者 {subject_id}")
        
        # 加载受试者数据
        samples, labels = load_shumi_subject_data(
            args.eeg_dir,
            args.events_dir,
            subject_id
        )
        
        if len(samples) == 0:
            print(f"警告: 受试者 {subject_id} 没有有效数据，跳过")
            continue
        
        # 转换为numpy数组
        samples = np.array(samples)  # (N, 32, 1000)
        labels = np.array(labels)  # (N,)
        
        # 统计各类别样本数
        class_counts = np.bincount(labels, minlength=2)
        print(f"  原始样本数: 左手={class_counts[0]}, 右手={class_counts[1]}")
        
        # 等比例增强（1:1）：每类生成100%数量
        num_generate = {
            0: class_counts[0],  # 左手: 100%
            1: class_counts[1]   # 右手: 100%
        }
        
        print(f"  生成目标: 左手={num_generate[0]}, 右手={num_generate[1]}")
        
        # 生成伪数据
        if sum(num_generate.values()) > 0:
            print(f"\n开始生成伪数据...")
            synthetic_data, synthetic_labels = generate_with_latent_z(
                model=model,
                diffusion=diffusion,
                pca_encoder=pca_encoder,
                real_samples=samples,
                real_labels=labels.tolist(),
                num_generate=num_generate,
                guidance_scale=args.guidance_scale,
                device=device,
                batch_size=args.batch_size
            )
            
            # 保存生成的伪数据（按类别分开保存）
            if len(synthetic_data) > 0:
                synthetic_tensor = torch.stack([torch.tensor(d, dtype=torch.float32) for d in synthetic_data])
                synthetic_labels_tensor = torch.tensor(synthetic_labels, dtype=torch.long)
                
                # 按类别分开保存
                for label in [0, 1]:
                    label_mask = synthetic_labels_tensor == label
                    if label_mask.any():
                        label_data = synthetic_tensor[label_mask]
                        label_labels = synthetic_labels_tensor[label_mask]
                        
                        # 文件名：sub_{subject_id:03d}_A.pt (左手), sub_{subject_id:03d}_B.pt (右手)
                        label_char = 'A' if label == 0 else 'B'
                        save_path = os.path.join(args.output_dir, f"sub_{subject_id:03d}_{label_char}.pt")
                        
                        torch.save({
                            'data': label_data,  # (M, 32, 1000)
                            'label': label_labels  # (M,)
                        }, save_path)
                        print(f"  类别{label} ({'左手' if label == 0 else '右手'}) 伪数据已保存: {save_path} (样本数: {len(label_data)})")
                
                # 同时保存一个包含所有类别的文件（可选，用于兼容性）
                save_path_all = os.path.join(args.output_dir, f"sub_{subject_id:03d}_synth.pt")
                torch.save({
                    'data': synthetic_tensor,  # (N, 32, 1000)
                    'label': synthetic_labels_tensor  # (N,)
                }, save_path_all)
                print(f"  全部类别伪数据已保存: {save_path_all} (样本数: {len(synthetic_data)})")
                
                # 打印统计信息
                synth_counts = np.bincount(synthetic_labels, minlength=2)
                print(f"  生成统计: 左手={synth_counts[0]}, 右手={synth_counts[1]}")
            else:
                print(f"  警告: 未生成任何伪数据")
        else:
            print(f"  跳过：无需生成数据")
    
    print(f"\n{'='*60}")
    print("全量生成完成！")
    print(f"所有生成的数据已保存到: {args.output_dir}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='SHU-MI数据集全量生成式数据增强（所有25个受试者）')
    parser.add_argument('--ckpt', type=str, 
                       default='/data3/liyh/pretrain_results/003-EEG_DiT/checkpoints/0320000.pt',
                       help='预训练模型路径')
    parser.add_argument('--eeg_dir', type=str, 
                       default='/data3/liutong/data/SHU-MI/edf',
                       help='EEG数据目录（EDF文件）')
    parser.add_argument('--events_dir', type=str,
                       default='/data3/liutong/data/SHU-MI/events',
                       help='事件目录（TSV文件）')
    parser.add_argument('--output_dir', type=str,
                       default='data/shumi_synthetic_all',
                       help='输出目录')
    parser.add_argument('--num_sampling_steps', type=int, default=250,
                       help='扩散模型采样步数')
    parser.add_argument('--guidance_scale', type=float, default=1.5,
                       help='Classifier-free guidance scale')
    parser.add_argument('--batch_size', type=int, default=8,
                       help='生成批次大小')
    parser.add_argument('--seed', type=int, default=42,
                       help='随机种子')
    
    args = parser.parse_args()
    main(args)
