"""
可视化生成的伪EEG数据与原始数据的对比
"""

import os
import numpy as np
import torch
import matplotlib.pyplot as plt
import argparse
import pickle
from preprocessing_cldrive import load_eeg_data, load_labels, segment_eeg_data, normalize_eeg


def load_synthetic_data(synthetic_file):
    """
    加载生成的伪数据
    
    Args:
        synthetic_file: .pt文件路径
    
    Returns:
        data: (N, 4, 2000) tensor
        labels: (N,) tensor
    """
    data_dict = torch.load(synthetic_file, map_location='cpu')
    data = data_dict['data']  # (N, 4, 2000)
    labels = data_dict['label']  # (N,)
    
    return data, labels


def load_original_data_for_subject(eeg_dir, labels_dir, subject_id):
    """
    加载指定被试者的原始数据
    
    Args:
        eeg_dir: EEG数据目录
        labels_dir: 标签目录
        subject_id: 被试者ID
    
    Returns:
        samples: list of (4, 2000) arrays
        labels: list of int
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
        
        # 分割成18个10秒片段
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


def plot_eeg_comparison(original_data, synthetic_data, original_label, synthetic_label, 
                        channels=['TP9', 'AF7', 'AF8', 'TP10'], 
                        sample_rate=200, save_path=None):
    """
    绘制原始EEG和生成EEG的对比图
    
    Args:
        original_data: (4, 2000) 原始数据
        synthetic_data: (4, 2000) 生成数据
        original_label: 原始标签 (0=Low, 1=Medium, 2=High)
        synthetic_label: 生成标签
        channels: 通道名称列表
        sample_rate: 采样率 (Hz)
        save_path: 保存路径
    """
    # 转换为numpy
    if isinstance(original_data, torch.Tensor):
        original_data = original_data.numpy()
    if isinstance(synthetic_data, torch.Tensor):
        synthetic_data = synthetic_data.numpy()
    
    # 确保形状正确
    if original_data.ndim == 3:
        original_data = original_data[0]  # 取第一个样本
    if synthetic_data.ndim == 3:
        synthetic_data = synthetic_data[0]
    
    num_channels, num_timepoints = original_data.shape
    
    # 创建时间轴（秒）
    time_axis = np.arange(num_timepoints) / sample_rate
    
    # 标签映射
    label_names = {0: 'Low', 1: 'Medium', 2: 'High'}
    original_label_name = label_names.get(original_label, f'Label {original_label}')
    synthetic_label_name = label_names.get(synthetic_label, f'Label {synthetic_label}')
    
    # 创建图形
    fig, axes = plt.subplots(num_channels, 1, figsize=(14, 2.5 * num_channels))
    if num_channels == 1:
        axes = [axes]
    
    # 为每个通道绘制对比图
    for ch_idx in range(num_channels):
        ax = axes[ch_idx]
        
        # 绘制原始数据
        ax.plot(time_axis, original_data[ch_idx], 
                label=f'Original ({original_label_name})', 
                color='blue', alpha=0.7, linewidth=1.5)
        
        # 绘制生成数据
        ax.plot(time_axis, synthetic_data[ch_idx], 
                label=f'Synthetic ({synthetic_label_name})', 
                color='red', alpha=0.7, linewidth=1.5, linestyle='--')
        
        ax.set_xlabel('Time (s)', fontsize=10)
        ax.set_ylabel(f'{channels[ch_idx]}\n(μV)', fontsize=10)
        ax.set_title(f'Channel {ch_idx+1}: {channels[ch_idx]}', fontsize=11, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper right', fontsize=9)
        ax.set_xlim(0, time_axis[-1])
    
    plt.suptitle('EEG Signal Comparison: Original vs Synthetic', 
                 fontsize=14, fontweight='bold', y=0.995)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"对比图已保存到: {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_multiple_comparisons(original_samples, synthetic_samples, 
                              original_labels, synthetic_labels,
                              num_comparisons=5, save_dir=None):
    """
    绘制多个样本的对比图
    
    Args:
        original_samples: list of (4, 2000) arrays
        synthetic_samples: (N, 4, 2000) tensor or array
        original_labels: list of int
        synthetic_labels: (N,) tensor or array
        num_comparisons: 要对比的样本数
        save_dir: 保存目录
    """
    # 转换为numpy
    if isinstance(synthetic_samples, torch.Tensor):
        synthetic_samples = synthetic_samples.numpy()
    if isinstance(synthetic_labels, torch.Tensor):
        synthetic_labels = synthetic_labels.numpy()
    
    num_synthetic = len(synthetic_samples)
    num_comparisons = min(num_comparisons, num_synthetic)
    
    # 为每个类别选择样本
    label_names = {0: 'Low', 1: 'Medium', 2: 'High'}
    channels = ['TP9', 'AF7', 'AF8', 'TP10']
    
    # 按类别分组
    for label in [0, 1, 2]:
        label_mask = synthetic_labels == label
        if not label_mask.any():
            continue
        
        label_synthetic = synthetic_samples[label_mask]
        num_label_samples = len(label_synthetic)
        
        # 选择要可视化的样本
        num_plot = min(3, num_label_samples)  # 每个类别最多3个
        
        print(f"\n类别 {label_names[label]} (生成样本数: {num_label_samples})")
        
        for i in range(num_plot):
            synthetic_sample = label_synthetic[i]
            synthetic_label = label
            
            # 从原始数据中找到相同类别的样本进行对比
            original_indices = [idx for idx, lbl in enumerate(original_labels) if lbl == label]
            if original_indices:
                # 随机选择一个原始样本
                import random
                original_idx = random.choice(original_indices)
                original_sample = np.array(original_samples[original_idx])
                original_label = original_labels[original_idx]
            else:
                # 如果没有相同类别的原始样本，使用第一个
                original_sample = np.array(original_samples[0])
                original_label = original_labels[0]
            
            # 绘制对比图
            save_path = None
            if save_dir:
                os.makedirs(save_dir, exist_ok=True)
                save_path = os.path.join(save_dir, f'comparison_label_{label}_sample_{i+1}.png')
            
            plot_eeg_comparison(
                original_sample, 
                synthetic_sample,
                original_label,
                synthetic_label,
                channels=channels,
                save_path=save_path
            )


def analyze_eeg_statistics(original_data, synthetic_data):
    """
    分析EEG数据的统计特性
    
    Args:
        original_data: (N, 4, 2000) 原始数据
        synthetic_data: (N, 4, 2000) 生成数据
    """
    # 转换为numpy
    if isinstance(original_data, torch.Tensor):
        original_data = original_data.numpy()
    if isinstance(synthetic_data, torch.Tensor):
        synthetic_data = synthetic_data.numpy()
    
    print("\n" + "="*60)
    print("EEG数据统计特性分析")
    print("="*60)
    
    # 基本统计
    print(f"\n原始数据:")
    print(f"  形状: {original_data.shape}")
    print(f"  均值: {np.mean(original_data):.4f}")
    print(f"  标准差: {np.std(original_data):.4f}")
    print(f"  最小值: {np.min(original_data):.4f}")
    print(f"  最大值: {np.max(original_data):.4f}")
    
    print(f"\n生成数据:")
    print(f"  形状: {synthetic_data.shape}")
    print(f"  均值: {np.mean(synthetic_data):.4f}")
    print(f"  标准差: {np.std(synthetic_data):.4f}")
    print(f"  最小值: {np.min(synthetic_data):.4f}")
    print(f"  最大值: {np.max(synthetic_data):.4f}")
    
    # 频域分析（使用FFT）
    def compute_power_spectrum(data, sample_rate=200):
        """计算功率谱"""
        # 对每个通道和样本计算FFT
        if data.ndim == 3:
            # (N, C, T)
            fft_data = np.fft.rfft(data, axis=2)
            power = np.abs(fft_data) ** 2
            # 平均所有样本和通道
            power_mean = np.mean(power, axis=(0, 1))
        else:
            # (C, T)
            fft_data = np.fft.rfft(data, axis=1)
            power = np.abs(fft_data) ** 2
            power_mean = np.mean(power, axis=0)
        
        freqs = np.fft.rfftfreq(data.shape[-1], 1/sample_rate)
        return freqs, power_mean
    
    # 计算功率谱
    orig_freqs, orig_power = compute_power_spectrum(original_data)
    synth_freqs, synth_power = compute_power_spectrum(synthetic_data)
    
    # 绘制功率谱对比
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(orig_freqs, orig_power, label='Original', alpha=0.7, linewidth=2)
    plt.plot(synth_freqs, synth_power, label='Synthetic', alpha=0.7, linewidth=2, linestyle='--')
    plt.xlabel('Frequency (Hz)', fontsize=11)
    plt.ylabel('Power', fontsize=11)
    plt.title('Power Spectral Density', fontsize=12, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xlim(0, 50)  # EEG主要频率范围在0-50Hz
    
    # 绘制时域对比（随机选择一个样本）
    plt.subplot(1, 2, 2)
    sample_idx = 0
    channel_idx = 0
    time_axis = np.arange(2000) / 200  # 10秒，200Hz
    
    if original_data.ndim == 3:
        orig_sample = original_data[sample_idx, channel_idx, :]
        synth_sample = synthetic_data[sample_idx, channel_idx, :]
    else:
        orig_sample = original_data[channel_idx, :]
        synth_sample = synthetic_data[channel_idx, :]
    
    plt.plot(time_axis, orig_sample, label='Original', alpha=0.7, linewidth=1.5)
    plt.plot(time_axis, synth_sample, label='Synthetic', alpha=0.7, linewidth=1.5, linestyle='--')
    plt.xlabel('Time (s)', fontsize=11)
    plt.ylabel('Amplitude (μV)', fontsize=11)
    plt.title(f'Time Domain (Sample {sample_idx+1}, Channel {channel_idx+1})', fontsize=12, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    save_path = 'eeg_statistics_comparison.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n统计对比图已保存到: {save_path}")
    plt.close()


def main(args):
    """
    主函数
    """
    print("="*60)
    print("EEG生成数据可视化")
    print("="*60)
    
    # 加载生成的伪数据
    if not os.path.exists(args.synthetic_file):
        print(f"错误: 生成数据文件不存在: {args.synthetic_file}")
        print("请先运行 generate_synthetic_data.py 生成数据")
        return
    
    print(f"\n加载生成数据: {args.synthetic_file}")
    synthetic_data, synthetic_labels = load_synthetic_data(args.synthetic_file)
    
    print(f"生成数据形状: {synthetic_data.shape}")
    print(f"生成标签分布: {np.bincount(synthetic_labels.numpy() if isinstance(synthetic_labels, torch.Tensor) else synthetic_labels)}")
    
    # 从文件名提取被试者ID
    filename = os.path.basename(args.synthetic_file)
    # 格式: sub_XXXX_A.pt 或 sub_XXXX_B.pt
    if 'sub_' in filename:
        subject_id_str = filename.split('_')[1]
        subject_id = int(subject_id_str)
    else:
        subject_id = args.subject_id
    
    # 加载原始数据
    print(f"\n加载被试者 {subject_id} 的原始数据...")
    original_samples, original_labels = load_original_data_for_subject(
        args.eeg_dir, 
        args.labels_dir, 
        subject_id
    )
    
    if len(original_samples) == 0:
        print(f"警告: 无法加载被试者 {subject_id} 的原始数据")
        print("将仅显示生成数据的统计特性")
        # 分析统计特性
        if isinstance(synthetic_data, torch.Tensor):
            synthetic_data_np = synthetic_data.numpy()
        else:
            synthetic_data_np = synthetic_data
        
        # 创建一个虚拟的原始数据用于对比（使用生成数据的统计特性）
        print("\n注意: 由于无法加载原始数据，将仅显示生成数据的特性")
        return
    
    print(f"原始数据样本数: {len(original_samples)}")
    print(f"原始标签分布: {np.bincount(original_labels)}")
    
    # 转换为numpy数组以便分析
    original_data_array = np.array(original_samples)  # (N, 4, 2000)
    
    if isinstance(synthetic_data, torch.Tensor):
        synthetic_data_np = synthetic_data.numpy()
    else:
        synthetic_data_np = synthetic_data
    
    # 分析统计特性
    analyze_eeg_statistics(original_data_array, synthetic_data_np)
    
    # 绘制多个对比图
    save_dir = args.save_dir if args.save_dir else 'visualization_results'
    print(f"\n绘制对比图...")
    plot_multiple_comparisons(
        original_samples,
        synthetic_data_np,
        original_labels,
        synthetic_labels.numpy() if isinstance(synthetic_labels, torch.Tensor) else synthetic_labels,
        num_comparisons=args.num_samples,
        save_dir=save_dir
    )
    
    print(f"\n{'='*60}")
    print("可视化完成！")
    print(f"结果保存在: {save_dir}")
    print("="*60)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='可视化生成的EEG数据')
    parser.add_argument('--synthetic_file', type=str, required=True, 
                       help='生成的.pt文件路径 (例如: data/synthetic_A/sub_1030_A.pt)')
    parser.add_argument('--eeg_dir', type=str, 
                       default='/data3/liutong/data/CL-Drive/EEG',
                       help='EEG数据目录')
    parser.add_argument('--labels_dir', type=str,
                       default='/data3/liutong/data/CL-Drive/Labels',
                       help='标签目录')
    parser.add_argument('--subject_id', type=int, default=None,
                       help='被试者ID (如果无法从文件名提取)')
    parser.add_argument('--num_samples', type=int, default=5,
                       help='每个类别要可视化的样本数')
    parser.add_argument('--save_dir', type=str, default='visualization_results',
                       help='保存可视化结果的目录')
    
    args = parser.parse_args()
    main(args)
