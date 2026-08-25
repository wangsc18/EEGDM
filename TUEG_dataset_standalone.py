"""
TUEG预训练数据集加载器 - 独立版本
用于在其他项目中使用TUEG预训练数据集

数据集信息:
- 路径: /data3/liyh/mdb
- 格式: LMDB数据库
- 通道数: 19
- 采样率: 200 Hz
- 每个样本: 30秒 (6000个时间点)
"""

import pickle
import lmdb
from torch.utils.data import Dataset
import torch
import random


def load_fn(x):
    """
    从EEG信号中提取30秒窗口并进行归一化
    
    Args:
        x: torch.Tensor, 形状为 (C, T)，其中C是通道数，T是时间点数
    
    Returns:
        torch.Tensor: 归一化后的30秒窗口，形状为 (C, 6000)
    """
    window_length = 30 * 200  # 30秒 × 200Hz = 6000个时间点
    data_length = x.shape[1]
    
    # 计算可以提取窗口的最大起始索引
    max_start_index = data_length - window_length
    
    # 随机选择起始位置
    if max_start_index > 0:
        index = random.randint(0, max_start_index - 1)
        x = x[:, index:index + window_length]
    else:
        # 如果数据长度不足，直接使用全部数据（可能会截断或填充）
        if data_length < window_length:
            # 如果数据太短，可以填充或截断
            # 这里选择截断到可用长度
            pass
    
    x = x.to(torch.float)
    
    # 归一化处理：每个通道零均值、单位方差
    mean = x.mean(dim=1, keepdim=True)
    std = x.std(dim=1, keepdim=True)
    # 避免除零
    std = torch.clamp(std, min=1e-8)
    x = (x - mean) / std
    
    return x


def to_tensor(array):
    """
    将numpy数组转换为torch.Tensor
    
    Args:
        array: numpy.ndarray
    
    Returns:
        torch.Tensor
    """
    return torch.from_numpy(array).float()


class PretrainingDataset(Dataset):
    """
    TUEG预训练数据集类
    
    从LMDB数据库中加载TUEG预训练数据。
    每个样本是19通道、30秒的EEG信号（采样率200Hz）。
    
    Args:
        dataset_dir (str): LMDB数据库目录路径
        transform (callable, optional): 可选的变换函数
    """
    
    def __init__(self, dataset_dir, transform=None):
        """
        初始化数据集
        
        Args:
            dataset_dir: LMDB数据库路径，例如 '/data3/liyh/mdb'
            transform: 可选的变换函数，对每个样本应用
        """
        super(PretrainingDataset, self).__init__()
        self.dataset_dir = dataset_dir
        self.transform = transform
        
        # 打开LMDB数据库（只读模式）
        self.db = lmdb.open(
            dataset_dir, 
            readonly=True, 
            lock=False, 
            readahead=True, 
            meminit=False
        )
        
        # 读取所有数据键
        with self.db.begin(write=False) as txn:
            keys_bytes = txn.get('__keys__'.encode())
            if keys_bytes is None:
                raise ValueError(f"无法在数据库中找到 '__keys__' 键。请检查数据库路径: {dataset_dir}")
            self.keys = pickle.loads(keys_bytes)
        
        print(f"成功加载数据集，共 {len(self.keys)} 个样本")
    
    def __len__(self):
        """返回数据集大小"""
        return len(self.keys)
    
    def __getitem__(self, idx):
        """
        获取单个样本
        
        Args:
            idx: 样本索引
        
        Returns:
            torch.Tensor: 形状为 (19, 6000) 的EEG信号
        """
        if idx >= len(self.keys):
            raise IndexError(f"索引 {idx} 超出数据集范围 [0, {len(self.keys)})")
        
        key = self.keys[idx]
        
        # 从LMDB读取数据
        with self.db.begin(write=False) as txn:
            data_bytes = txn.get(key.encode())
            if data_bytes is None:
                raise KeyError(f"无法在数据库中找到键: {key}")
            patch = pickle.loads(data_bytes)
        
        # 转换为torch.Tensor
        patch = to_tensor(patch)
        
        # 原始形状: (C, num_segments, T)
        # 重塑为: (C, num_segments * T)
        C, num_segments, T = patch.shape
        patch = patch.reshape(C, num_segments * T)
        
        # 提取30秒窗口并归一化
        patch = load_fn(patch)
        
        # 应用可选的变换
        if self.transform is not None:
            patch = self.transform(patch)
        
        return patch
    
    def __del__(self):
        """关闭数据库连接"""
        if hasattr(self, 'db'):
            self.db.close()


# 便捷函数：创建训练和验证数据集
def create_train_val_datasets(dataset_dir, train_ratio=0.95, random_seed=42):
    """
    创建训练集和验证集
    
    Args:
        dataset_dir: LMDB数据库路径
        train_ratio: 训练集比例，默认0.95
        random_seed: 随机种子，用于可重复的数据分割
    
    Returns:
        train_dataset, val_dataset: 训练集和验证集
    """
    from torch.utils.data import random_split
    
    # 设置随机种子
    torch.manual_seed(random_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(random_seed)
    random.seed(random_seed)
    
    # 加载完整数据集
    full_dataset = PretrainingDataset(dataset_dir)
    
    # 分割数据集
    n = len(full_dataset)
    train_size = int(train_ratio * n)
    val_size = n - train_size
    
    train_dataset, val_dataset = random_split(
        full_dataset, 
        [train_size, val_size],
        generator=torch.Generator().manual_seed(random_seed)
    )
    
    return train_dataset, val_dataset


if __name__ == "__main__":
    # 测试代码
    print("测试TUEG数据集加载...")
    
    # 创建数据集
    dataset = PretrainingDataset('/data3/liyh/mdb')
    print(f"数据集大小: {len(dataset)}")
    
    # 获取一个样本
    sample = dataset[0]
    print(f"样本形状: {sample.shape}")
    print(f"数据类型: {sample.dtype}")
    print(f"数据范围: [{sample.min():.4f}, {sample.max():.4f}]")
    
    # 测试数据分割
    print("\n测试数据集分割...")
    train_dataset, val_dataset = create_train_val_datasets('/data3/liyh/mdb')
    print(f"训练集大小: {len(train_dataset)}")
    print(f"验证集大小: {len(val_dataset)}")
    
    print("\n测试完成！")
