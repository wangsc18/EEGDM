import pickle

import lmdb
from torch.utils.data import Dataset
import torch
import random

def load_fn(x):
    
    window_length = 30*200  # 取 4 秒信号（每秒 256Hz）
    data_length = x.shape[1]  

    # Calculate the maximum starting index for the windows
    max_start_index = data_length - window_length

    # Generate random indices
    if max_start_index>0:
        index = random.randint(0, max_start_index - 1)
        x = x[:, index:index + window_length]
    x = x.to(torch.float)

    # 归一化处理
    mean = x.mean(dim=1, keepdim=True)
    std = x.std(dim=1, keepdim=True)
    x = (x - mean) / std

    return x

def to_tensor(array):
    return torch.from_numpy(array).float()

class PretrainingDataset(Dataset):
    def __init__(
            self,
            dataset_dir
    ):
        super(PretrainingDataset, self).__init__()
        self.db = lmdb.open(dataset_dir, readonly=True, lock=False, readahead=True, meminit=False)
        with self.db.begin(write=False) as txn:
            print(self.db)
            self.keys = pickle.loads(txn.get('__keys__'.encode()))
        # self.keys = self.keys[:100000]

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, idx):
        key = self.keys[idx]

        with self.db.begin(write=False) as txn:
            patch = pickle.loads(txn.get(key.encode()))

        patch = to_tensor(patch)
        # print(patch.shape)
        C, num_segments, T = patch.shape
        patch = patch.reshape(C, num_segments * T)
        patch = load_fn(patch)
        return patch