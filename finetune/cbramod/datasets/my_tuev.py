import os
import pickle
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import Dataset, Subset
from sklearn.preprocessing import StandardScaler


class TUEVLikeYoursDataset(Dataset):
    def __init__(self, file_paths):
        self.file_paths = sorted(file_paths)

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        file_path = self.file_paths[idx]

        with open(file_path, "rb") as f:
            raw_data = pickle.load(f)

        data = raw_data["signal"]          # (16, 1000)
        label = raw_data["label"] - 1      # 1~6 -> 0~5

        label = int(np.asarray(label).squeeze())

        # Match CBraMod original: simple /100 scaling (NOT StandardScaler)
        data = data / 100.0

        # CBraMod TUEV 输入: (C, S, P) = (16, 5, 200)
        data = data.reshape(16, 5, 200)

        return torch.tensor(data, dtype=torch.float32), torch.tensor(label, dtype=torch.long)


def collect_pkl_files(folder):
    file_paths = []
    for root, _, files in os.walk(folder):
        for file_name in files:
            if file_name.endswith(".pkl"):
                file_paths.append(os.path.join(root, file_name))
    return sorted(file_paths)


def balance_subset(dataset, fraction=0.1):
    label_to_indices = defaultdict(list)

    for idx in range(len(dataset)):
        _, label = dataset[idx]
        label_to_indices[int(label.item())].append(idx)

    balanced_indices = []
    for _, indices in label_to_indices.items():
        n_samples = int(len(indices) * fraction)
        balanced_indices.extend(indices[:n_samples])

    return Subset(dataset, balanced_indices)


def load_tuev_like_yours(path):
    train_files = collect_pkl_files(os.path.join(path, "processed_train"))
    test_files = collect_pkl_files(os.path.join(path, "processed_eval"))

    train_dataset = TUEVLikeYoursDataset(train_files)
    test_dataset = TUEVLikeYoursDataset(test_files)

    val_dataset = balance_subset(test_dataset, 0.1)

    print(
        "TUEV-like-yours split:",
        "train_size:", len(train_dataset),
        "val_size:", len(val_dataset),
        "test_size:", len(test_dataset),
    )

    return {
        "train": train_dataset,
        "val": val_dataset,
        "test": test_dataset,
    }