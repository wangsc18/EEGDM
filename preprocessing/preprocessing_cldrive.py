import os
import numpy as np
import pandas as pd
import pickle
from tqdm import tqdm
from sklearn.preprocessing import StandardScaler
from scipy.signal import resample

"""
CL-Drive数据集预处理脚本（改进版）
- 21个被试者
- 4通道EEG，256Hz采样率（下采样到200Hz以匹配预训练模型）
- 每个level有18个10秒片段
- 标签：1-3为低负荷(0)，4-6为中负荷(1)，7-8为高负荷(2)

改进点：
1. 使用按通道归一化（与预训练一致），而不是按时间点归一化
2. 更好的NaN处理
"""

def load_eeg_data(eeg_file_path, original_fs=256, target_fs=200):
    """
    加载EEG CSV文件并下采样到200Hz
    """
    df = pd.read_csv(eeg_file_path)
    # 提取4个通道的数据（排除Timestamp列）
    channels = ['TP9', 'AF7', 'AF8', 'TP10']
    eeg_data = df[channels].values.T  # (4, time_points)
    
    # 下采样到200Hz以匹配预训练模型
    if original_fs != target_fs:
        _, num_samples = eeg_data.shape
        target_samples = int(num_samples * target_fs / original_fs)
        eeg_data = resample(eeg_data, target_samples, axis=1)
    
    return eeg_data

def load_labels(label_file_path, level):
    """加载标签文件，返回指定level的标签"""
    df = pd.read_csv(label_file_path)
    # 获取lvl_{level}列的标签
    lvl_col = f'lvl_{level}'
    if lvl_col not in df.columns:
        return None
    
    labels = df[lvl_col].values  # 18个标签
    # 标签映射：1-3 -> 0 (低), 4-6 -> 1 (中), 7-9 -> 2 (高)
    mapped_labels = []
    for label in labels:
        if pd.isna(label):
            mapped_labels.append(-1)  # 无效标签
        else:
            label_int = int(label)
            if 1 <= label_int <= 3:
                mapped_labels.append(0)  # 低负荷
            elif 4 <= label_int <= 6:
                mapped_labels.append(1)  # 中负荷
            elif 7 <= label_int <= 9:
                mapped_labels.append(2)  # 高负荷
            else:
                mapped_labels.append(-1)
    
    return np.array(mapped_labels)

def segment_eeg_data(eeg_data, segment_length=2000, num_segments=18):
    """
    将EEG数据分割成指定数量的10秒片段（2000个时间点，200Hz * 10秒）
    """
    _, total_length = eeg_data.shape
    segments = []
    
    # 确保有足够的数据
    required_length = num_segments * segment_length
    if total_length < required_length:
        print(f"警告: 数据长度 {total_length} 小于所需长度 {required_length}")
        return []
    
    for i in range(num_segments):
        start_idx = i * segment_length
        end_idx = start_idx + segment_length
        segment = eeg_data[:, start_idx:end_idx]  # (4, 2000)
        segments.append(segment)
    
    return segments

def normalize_eeg_channel_wise(segment):
    """
    按通道归一化（与预训练一致）
    每个通道独立计算均值和标准差
    """
    normalized = segment.copy().astype(np.float32)
    for ch in range(segment.shape[0]):
        ch_data = segment[ch, :].astype(np.float32)
        mean = np.mean(ch_data)
        std = np.std(ch_data)
        
        # 检查是否有NaN或Inf
        if np.isnan(mean) or np.isinf(mean) or np.isnan(std) or np.isinf(std):
            normalized[ch, :] = 0.0
            continue
        
        if std < 1e-9:  # 如果标准差接近0（常数信号）
            normalized[ch, :] = 0.0
        else:
            normalized[ch, :] = (ch_data - mean) / std
        
        # 再次检查归一化后的结果
        if np.isnan(normalized[ch, :]).any() or np.isinf(normalized[ch, :]).any():
            normalized[ch, :] = 0.0
    
    return normalized

def process_cldrive_dataset(eeg_dir, labels_dir, output_dir):
    """
    处理CL-Drive数据集（改进版：使用按通道归一化）
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 获取所有被试者ID
    subject_dirs = [d for d in os.listdir(eeg_dir) if os.path.isdir(os.path.join(eeg_dir, d))]
    subject_ids = sorted([int(sid) for sid in subject_dirs])
    
    print(f"找到 {len(subject_ids)} 个被试者: {subject_ids}")
    
    all_samples = []
    all_labels = []
    all_subject_ids = []
    
    for subject_id in tqdm(subject_ids, desc="处理被试者"):
        subject_dir = os.path.join(eeg_dir, str(subject_id))
        label_file = os.path.join(labels_dir, f"{subject_id}.csv")
        
        if not os.path.exists(label_file):
            print(f"警告: 被试者 {subject_id} 的标签文件不存在")
            continue
        
        # 处理每个level（1-9）
        for level in range(1, 10):
            eeg_file = os.path.join(subject_dir, f"eeg_data_level_{level}.csv")
            
            if not os.path.exists(eeg_file):
                continue
            
            # 加载EEG数据
            eeg_data = load_eeg_data(eeg_file)
            
            # 加载标签
            labels = load_labels(label_file, level)
            if labels is None:
                continue
            
            # 分割成18个10秒片段（下采样到200Hz后，10秒=2000时间点）
            segments = segment_eeg_data(eeg_data, segment_length=2000, num_segments=18)
            
            # 确保有18个片段
            num_segments = len(segments)
            if num_segments != 18:
                print(f"警告: 被试者 {subject_id} level {level} 只有 {num_segments} 个片段，跳过")
                continue
            
            # 处理每个片段
            for seg_idx in range(min(18, num_segments)):
                segment = segments[seg_idx]
                label = labels[seg_idx]
                
                # 跳过无效标签
                if label == -1:
                    continue
                
                # 归一化（按通道归一化，与预训练一致）
                segment_normalized = normalize_eeg_channel_wise(segment)
                
                all_samples.append(segment_normalized)
                all_labels.append(label)
                all_subject_ids.append(subject_id)
    
    # 转换为numpy数组
    all_samples = np.array(all_samples)  # (N, 4, 2000) - 下采样到200Hz后
    all_labels = np.array(all_labels)
    all_subject_ids = np.array(all_subject_ids)
    
    print(f"\n处理完成:")
    print(f"  总样本数: {len(all_samples)}")
    print(f"  数据形状: {all_samples.shape}")
    print(f"  标签分布: {np.bincount(all_labels)}")
    print(f"  被试者数: {len(np.unique(all_subject_ids))}")
    
    # 保存处理后的数据
    output_file = os.path.join(output_dir, 'cldrive_processed_improved.pkl')
    with open(output_file, 'wb') as f:
        pickle.dump({
            'data': all_samples,
            'labels': all_labels,
            'subject_ids': all_subject_ids
        }, f)
    
    print(f"\n数据已保存到: {output_file}")
    return all_samples, all_labels, all_subject_ids

if __name__ == '__main__':
    eeg_dir = '/home/liutong/EEGDM/downstream/cl-drive/EEG'
    labels_dir = '/home/liutong/EEGDM/downstream/cl-drive/Labels'
    output_dir = '/home/liutong/EEGDM/downstream/cl-drive/processed'
    
    process_cldrive_dataset(eeg_dir, labels_dir, output_dir)

