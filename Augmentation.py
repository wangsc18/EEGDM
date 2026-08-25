import numpy as np
import torch

def add_gaussian_noise(eeg_signal, noise_factor=0.1):
    """
    向EEG信号添加高斯噪声，标准差根据信号的平均值动态设置
    :param eeg_signal: numpy array, shape (62, 400)
    :param noise_factor: float, 噪声因子，用于控制噪声的强度
    :return: numpy array, 增强后的EEG信号
    """
    noise_std = np.mean(np.abs(eeg_signal)) * noise_factor
    noise = np.random.normal(0, noise_std, eeg_signal.shape)
    return eeg_signal + noise

def add_random_shift(eeg_signal, max_shift=50):
    """
    随机平移EEG信号
    :param eeg_signal: numpy array, shape (62, 400)
    :param max_shift: int, 最大平移量
    :return: numpy array, 平移后的EEG信号
    """
    shift = np.random.randint(-max_shift, max_shift)
    return np.roll(eeg_signal, shift, axis=1)

def add_random_scaling(eeg_signal, min_scale=0.8, max_scale=1.2):
    """
    随机缩放EEG信号
    :param eeg_signal: numpy array, shape (62, 400)
    :param min_scale: float, 最小缩放比例
    :param max_scale: float, 最大缩放比例
    :return: numpy array, 缩放后的EEG信号
    """
    scale = np.random.uniform(min_scale, max_scale)
    return eeg_signal * scale

def add_random_flip(eeg_signal):
    """
    随机翻转EEG信号
    :param eeg_signal: numpy array, shape (62, 400)
    :return: numpy array, 翻转后的EEG信号
    """
    if np.random.rand() < 0.5:
        return np.flip(eeg_signal, axis=1)
    return eeg_signal

def smooth_time_mask(eeg_signal, mask_length=0.4, transition_width=0.1):
    """
    在EEG信号中平滑地设置一段为零
    :param eeg_signal: numpy array, shape (C, T)
    :param mask_length: float, 掩码的长度（秒）
    :param transition_width: float, 过渡宽度（秒）
    :return: numpy array, 增强后的EEG信号
    """
    sample_rate = 200  # 采样频率
    sample_length = int(mask_length * sample_rate)  # 转换为样本数
    transition_samples = int(transition_width * sample_rate)
    
    # 确保有足够的长度
    if eeg_signal.shape[1] < sample_length + 2 * transition_samples:
        return eeg_signal  # 如果长度不够，直接返回原信号
    
    mask = np.ones(eeg_signal.shape, dtype=eeg_signal.dtype)  # 初始化掩码为1
    for ch in range(eeg_signal.shape[0]):
        max_start = eeg_signal.shape[1] - sample_length - transition_samples
        if max_start <= transition_samples:
            continue  # 如果长度不够，跳过这个通道
        
        t_start = np.random.randint(transition_samples, max_start)
        t_end = t_start + sample_length
        
        # 设置信号为0的区域
        mask[ch, t_start:t_end] = 0
        
        # 创建平滑过渡
        if transition_samples > 0:
            mask[ch, t_start:t_start+transition_samples] = np.linspace(1, 0, transition_samples)
            if t_end + transition_samples <= eeg_signal.shape[1]:
                mask[ch, t_end:t_end+transition_samples] = np.linspace(0, 1, transition_samples)
    
    result = eeg_signal * mask
    # 检查结果是否有NaN或Inf
    if np.isnan(result).any() or np.isinf(result).any():
        return eeg_signal  # 如果有问题，返回原信号
    
    return result

def random_augmentation(batch_eeg_signal):
    """
    对一个批次的EEG信号进行随机增强
    :param batch_eeg_signal: numpy array, shape (N, C, T)
    :return: numpy array, 增强后的EEG信号
    """
    N, C, T = batch_eeg_signal.shape
    augmented_batch_signal_1 = batch_eeg_signal.clone().detach().cpu().numpy()
    augmented_batch_signal_2 = batch_eeg_signal.clone().detach().cpu().numpy()
    
    
    # 应用增强
    for i in range(N):
        augmented_batch_signal_1[i] = smooth_time_mask(augmented_batch_signal_1[i])
        augmented_batch_signal_2[i] = add_random_scaling(augmented_batch_signal_2[i])
    
    return (torch.tensor(augmented_batch_signal_1, dtype=torch.float32),
            torch.tensor(augmented_batch_signal_2, dtype=torch.float32))


if __name__ == "__main__":
    # 生成随机的EEG信号
    eeg_signal = np.random.randn(62, 400)
    
    # 添加高斯噪声
    noisy_signal = add_gaussian_noise(eeg_signal, noise_factor=0.1)
    
    # 随机平移
    shifted_signal = add_random_shift(eeg_signal, max_shift=50)
    
    # 随机缩放
    scaled_signal = add_random_scaling(eeg_signal, min_scale=0.8, max_scale=1.2)
    
    # 随机翻转
    flipped_signal = add_random_flip(eeg_signal)
    
    # 平滑时间掩码
    masked_signal = smooth_time_mask(eeg_signal, mask_length=0.4, transition_width=0.1)