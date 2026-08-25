import os
import re
import numpy as np
import pickle
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
from sklearn.preprocessing import StandardScaler
from scipy.signal import resample
from sklearn.model_selection import train_test_split
import random
import scipy.io as sio
import scipy
import torch
from scipy.signal import resample
import lmdb

class SEED_Dataset(Dataset):
    def __init__(self, data, label):
        self.data = data
        self.label = label
        self.scaler = StandardScaler()
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        data = self.data[idx]
        label = self.label[idx]
        data = self.scaler.fit_transform(data.T).T  # 归一化处理
        return data, label

def create_SEEDV_Dataset(path):    
    seg_length = 200
    seg_X = []
    seg_Y = []

    files = os.listdir(path)

    for file_name in files:
        if not file_name.endswith('.npz'):
            continue
        data = np.load(os.path.join(path, file_name))
        X = pickle.loads(data['label'])
        Y = pickle.loads(data['data'])

        for i in range(len(X)):
            num_seg = Y[i].shape[1] // seg_length
            seg_data = Y[i][:, :num_seg * seg_length]
            seg_data = seg_data.reshape((num_seg, 62, seg_length))

            # 归一化处理
            scaler = StandardScaler()
            for j in range(num_seg):
                if np.isnan(seg_data[j]).any() or np.isnan(X[i]).any():
                    print(f"Skipping segment {j} in file {file_name} due to NaN values.")
                    continue
                scalered_Y = scaler.fit_transform(seg_data[j].T).T
                seg_X.append(X[i])
                seg_Y.append(scalered_Y)
    
    seg_X = np.array(seg_X)
    seg_Y = np.array(seg_Y)

    return SEED_Dataset(seg_Y, seg_X)

def create_SEED_Dataset(path):
    seg_length = 800
    seg_X = []
    seg_Y = []

    # 遍历文件夹下所有子文件夹中的npz文件
    for root, dirs, files in os.walk(path):
        for file_name in files:
            if not file_name.endswith('.npz'):
                continue
            data = np.load(os.path.join(root, file_name))
            X = data['label']
            Y = data['data']

            num_seg = Y.shape[1] // seg_length
            seg_data = Y[:, :num_seg * seg_length]
            seg_data = seg_data.reshape((num_seg, 62, seg_length))

            # 归一化处理
            scaler = StandardScaler()
            for j in range(num_seg):
                if np.isnan(seg_data[j]).any() or np.isnan(X).any():
                    print(f"Skipping segment {j} in file {file_name} due to NaN values.")
                    continue
                scalered_Y = scaler.fit_transform(seg_data[j].T).T
                seg_X.append(X)
                seg_Y.append(scalered_Y)
                
    seg_X = np.array(seg_X)
    seg_Y = np.array(seg_Y)

    return SEED_Dataset(seg_Y, seg_X)

# class TUAB_Dataset(Dataset):
#     def __init__(self, file_paths, labels):
#         self.file_paths = file_paths
#         self.labels = labels
#         self.segment_indices = []
        
#         # 预处理所有文件，记录每个文件中的分段索引
#         for file_idx, file_path in enumerate(self.file_paths):
#             data = np.load(file_path, mmap_mode='r')
#             for key in data.files:
#                 if key.startswith('segment_'):
#                     self.segment_indices.append((file_idx, key))
    
#     def __len__(self):
#         return len(self.segment_indices)
    
#     def __getitem__(self, idx):
#         file_idx, segment_key = self.segment_indices[idx]
#         file_path = self.file_paths[file_idx]
#         data = np.load(file_path, mmap_mode='r')
#         segment = data[segment_key]
#         label = self.labels[file_idx]

#         # 归一化处理
#         scaler = StandardScaler()
#         segment = scaler.fit_transform(segment.T).T

#         return segment, label

class TUAB_Dataset(Dataset):
    def __init__(self, file_paths, mode='train'):
        self.files = file_paths

    def __len__(self):
        return len((self.files))

    def __getitem__(self, idx):
        file = self.files[idx]
        data_dict = pickle.load(open(file, 'rb'))
        data = data_dict['X']
        label = data_dict['y']
        scaler = StandardScaler()
        data = scaler.fit_transform(data.T).T
        return data, label

    def collate(self, batch):
        x_data = np.array([x[0] for x in batch])
        y_label = np.array([x[1] for x in batch])
        return to_tensor(x_data), to_tensor(y_label)

def create_TUAB_Dataset(path='../Dataset/TUAB/output/train'):
    # file_paths = []
    # labels = []

    # for root, dirs, files in os.walk(path):
    #     for file_name in files:
    #         if not file_name.endswith('.npz'):
    #             continue
    #         file_path = os.path.join(root, file_name)
    #         label = 1 if 'abnormal' in root else 0  # 1 表示 abnormal，0 表示 normal
    #         file_paths.append(file_path)
    #         labels.append(label)
    
    # return TUAB_Dataset(file_paths, labels)
    train_file_paths = []
    eval_file_paths = []
    test_file_paths = []
    train_path = os.path.join(path, 'train')
    for root, dirs, files in os.walk(train_path):
        for file_name in files:
            if not file_name.endswith('.pkl'):
                continue
            file_path = os.path.join(root, file_name)
            train_file_paths.append(file_path)
    
    eval_path = os.path.join(path, 'val')
    for root, dirs, files in os.walk(eval_path):
        for file_name in files:
            if not file_name.endswith('.pkl'):
                continue
            file_path = os.path.join(root, file_name)
            eval_file_paths.append(file_path)

    test_path = os.path.join(path, 'test')
    for root, dirs, files in os.walk(test_path):
        for file_name in files:
            if not file_name.endswith('.pkl'):
                continue
            file_path = os.path.join(root, file_name)
            test_file_paths.append(file_path)
    
    train_dataset = TUAB_Dataset(train_file_paths, 'train')
    eval_dataset = TUAB_Dataset(eval_file_paths, 'val')
    test_dataset = TUAB_Dataset(eval_file_paths, 'test')

    return train_dataset, eval_dataset, test_dataset

class TUEV_Dataset(Dataset):
    def __init__(self, file_paths):
        self.file_paths = file_paths

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        file_path = self.file_paths[idx]
        with open(file_path, 'rb') as f:
            raw_data = pickle.load(f)
            data = raw_data['signal']
            label = raw_data['label'] - 1 # 原本是1-6

        # 上采样
        # num_samples = data.shape[1]
        # target_num_samples = int(num_samples * 256 / 200)
        # data = resample(data, target_num_samples, axis=1)
        
        # 归一化处理
        scaler = StandardScaler()
        data = scaler.fit_transform(data.T).T
        
        return data, label
    
def create_TUEV_Dataset(path='./dataset/finetune/TUEV'):
    train_file_paths = []
    eval_file_paths = []

    train_path = os.path.join(path, 'processed_train')
    for root, dirs, files in os.walk(train_path):
        for file_name in files:
            if not file_name.endswith('.pkl'):
                continue
            file_path = os.path.join(root, file_name)
            train_file_paths.append(file_path)
    
    eval_path = os.path.join(path, 'processed_eval')
    for root, dirs, files in os.walk(eval_path):
        for file_name in files:
            if not file_name.endswith('.pkl'):
                continue
            file_path = os.path.join(root, file_name)
            eval_file_paths.append(file_path)
    
    train_dataset = TUEV_Dataset(train_file_paths)
    eval_dataset = TUEV_Dataset(eval_file_paths)

    return train_dataset, eval_dataset

class PhysioNetDataset(Dataset):
    def __init__(self, data_dir, mode='train'):
        self.db = lmdb.open(data_dir, readonly=True, lock=False, readahead=True, meminit=False)
        with self.db.begin(write=False) as txn:
            self.keys = pickle.loads(txn.get('__keys__'.encode()))[mode]

    def __len__(self):
        return len((self.keys))

    def __getitem__(self, idx):
        key = self.keys[idx]
        with self.db.begin(write=False) as txn:
            pair = pickle.loads(txn.get(key.encode()))
        data = pair['sample']
        label = pair['label']
        data = data/100
        data_shape = data.shape  # (C, 4, 200)
        data = data.reshape(data_shape[0], -1)
        # scaler = StandardScaler()
        # data = scaler.fit_transform(data.T).T
        return data, label

    def collate(self, batch):
        x_data = np.array([x[0] for x in batch])
        y_label = np.array([x[1] for x in batch])
        return to_tensor(x_data), to_tensor(y_label).long()

def create_PhysioNet_Dataset(path='../Dataset/TUAB/output/train'):
    train_dataset = PhysioNetDataset(path, 'train')
    eval_dataset = PhysioNetDataset(path, 'val')
    test_dataset = PhysioNetDataset(path, 'test')

    return train_dataset, eval_dataset, test_dataset

class BCICDataset(Dataset):
    def __init__(self, data_dir, mode='train',):
        self.db = lmdb.open(data_dir, readonly=True, lock=False, readahead=True, meminit=False)
        with self.db.begin(write=False) as txn:
            self.keys = pickle.loads(txn.get('__keys__'.encode()))[mode]

    def __len__(self):
        return len((self.keys))

    def __getitem__(self, idx):
        key = self.keys[idx]
        with self.db.begin(write=False) as txn:
            pair = pickle.loads(txn.get(key.encode()))
        data = pair['sample']
        label = pair['label']
        # data = data/100
        # data_shape = data.shape
        # data = data.reshape(data_shape[0], -1)
        scaler = StandardScaler()
        data = scaler.fit_transform(data.T).T
        return data, label

    def collate(self, batch):
        x_data = np.array([x[0] for x in batch])
        y_label = np.array([x[1] for x in batch])
        return to_tensor(x_data), to_tensor(y_label).long()

def create_BCIC_Dataset(path='../Dataset/TUAB/output/train'):
    train_dataset = BCICDataset(path, 'train')
    eval_dataset = BCICDataset(path, 'val')
    test_dataset = BCICDataset(path, 'test')
    return train_dataset, eval_dataset, test_dataset

class SleepEDFDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        """
        root_dir: 数据根目录，例如 "../Data/SLEEPEDF/TrainFold"，
                  此目录下还有若干子文件夹（例如 "0","1","2","3","4"），文件夹名称对应标签。
        transform: 可选的数据预处理操作
        """
        self.root_dir = root_dir
        self.transform = transform
        self.file_list = []
        # 遍历所有子文件夹，找到所有 .pt 文件
        for subdir, _, files in os.walk(root_dir):
            for file in files:
                if file.endswith('.pt'):
                    self.file_list.append(os.path.join(subdir, file))
    
    def __len__(self):
        return len(self.file_list)
    
    def __getitem__(self, idx):
        file_path = self.file_list[idx]
        # 加载张量，形状应为 (2, 3000)
        data = torch.load(file_path)
        # 根据文件所在父文件夹名称获取标签
        label_str = os.path.basename(os.path.dirname(file_path))
        try:
            label = int(label_str)
        except Exception:
            label = None
        if self.transform:
            data = self.transform(data)
        return data, label

def create_sleepedf_dataset(subject_ids, root_dir, transform=None):
    filtered_files = []
    # 遍历指定目录及其子目录，筛选出文件名符合命名规则且 subject id 在给定列表中的文件
    for subdir, _, files in os.walk(root_dir):
        for file in files:
            if file.endswith('.pt'):
                # 假设文件名格式为 "s{subject_id}_xxx.pt"
                m = re.match(r"^s(\d+)_", file)
                if m:
                    sub_id = int(m.group(1))
                    if sub_id in subject_ids:
                        filtered_files.append(os.path.join(subdir, file))
    # 构造一个 SleepEDFDataset 对象，并直接赋值 file_list 为筛选后的列表
    dataset = SleepEDFDataset.__new__(SleepEDFDataset)
    dataset.root_dir = root_dir
    dataset.transform = transform
    dataset.file_list = filtered_files
    return dataset

def temporal_interpolation(x, desired_sequence_length, mode='nearest', use_avg=True):
    # print(x.shape)
    # squeeze and unsqueeze because these are done before batching
    if use_avg:
        x = x - torch.mean(x, dim=-2, keepdim=True)
    if len(x.shape) == 2:
        return torch.nn.functional.interpolate(x.unsqueeze(0), desired_sequence_length, mode=mode).squeeze(0)
    # Supports batch dimension
    elif len(x.shape) == 3:
        return torch.nn.functional.interpolate(x, desired_sequence_length, mode=mode)
    else:
        raise ValueError("TemporalInterpolation only support sequence of single dim channels with optional batch")


def EA(x,new_R = None):
    # print(x.shape)
    '''
    The Eulidean space alignment approach for EEG data.

    Arg:
        x:The input data,shape of NxCxS
        new_R：The reference matrix.
    Return:
        The aligned data.
    '''
    
    xt = np.transpose(x,axes=(0,2,1))
    # print('xt shape:',xt.shape)
    E = np.matmul(x,xt)
    # print(E.shape)
    R = np.mean(E, axis=0)
    # print('R shape:',R.shape)

    R_mat = scipy.linalg.fractional_matrix_power(R,-0.5)
    new_x = np.einsum('n c s,r c -> n r s',x,R_mat)
    if new_R is None:
        return new_x

    new_x = np.einsum('n c s,r c -> n r s',new_x,scipy.linalg.fractional_matrix_power(new_R,0.5))
    
    return new_x

class eeg_dataset(Dataset):
    '''
    A class need to input the Dataloader in the pytorch.
    '''
    def __init__(self,feature,label,subject_id=None):
        super(eeg_dataset,self).__init__()

        self.x = feature
        self.y = label
        self.s = subject_id

    def __len__(self):
        return len(self.y)

    def __getitem__(self, index):
        return self.x[index], self.y[index]
    
    def get_num_class(self, num_class=[1,1,1,1]):
        res = [[] for i in num_class]
        idxs = [i for i in range(len(self.y))]
        while sum(num_class)>0:
            i = random.choice(idxs)
            label = self.y[i]
            label = int(label)
            if num_class[label]>0:
                num_class[label]-=1
                res[label].append((self.x[i],self.y[i]))
            
        re2= []
        for r in res:
            re2.extend(r)
        x = torch.stack([x[0] for x in re2], dim=0)
        
        y = torch.stack([x[1] for x in re2], dim=0)
        
        return x, y     
    
    def get_num_subject(self, num_class=[1,1,1,1,1,1,1,1]):
        res = [[] for i in num_class]
        idxs = [i for i in range(len(self.y))]
        while sum(num_class)>0:
            i = random.choice(idxs)
            s = self.s[i]
            s = int(s)
            if num_class[s]>0:
                num_class[s]-=1
                res[s].append((self.x[i],self.y[i]))
            
        re2= []
        for r in res:
            re2.extend(r)
        x = torch.stack([x[0] for x in re2], dim=0)
        y = torch.stack([x[1] for x in re2], dim=0)
        
        return x, y        

# BCIC数据集
def get_BCIC_data(sub,data_path,few_shot_number = 1, is_few_EA = False, target_sample=-1, use_avg=True, use_channels=None):
    
    target_session_1_path = os.path.join(data_path,r'sub{}_train/Data.mat'.format(sub))
    target_session_2_path = os.path.join(data_path,r'sub{}_test/Data.mat'.format(sub))

    session_1_data = sio.loadmat(target_session_1_path)
    session_2_data = sio.loadmat(target_session_2_path)
    R = None
    if is_few_EA is True:
        session_1_x = EA(session_1_data['x_data'],R)
    else:
        session_1_x = session_1_data['x_data']
        
    if is_few_EA is True:
        session_2_x = EA(session_2_data['x_data'],R)
    else:
        session_2_x = session_2_data['x_data']
    
    # -- debug for BCIC 2b
    test_x_1 = torch.FloatTensor(session_1_x)      
    test_y_1 = torch.LongTensor(session_1_data['y_data']).reshape(-1)

    test_x_2 = torch.FloatTensor(session_2_x)      
    test_y_2 = torch.LongTensor(session_2_data['y_data']).reshape(-1)
    
    if target_sample>0:
        test_x_1 = temporal_interpolation(test_x_1, target_sample, use_avg=use_avg)
        test_x_2 = temporal_interpolation(test_x_2, target_sample, use_avg=use_avg)
    if use_channels is not None:
        test_dataset = eeg_dataset(torch.cat([test_x_1,test_x_2],dim=0)[:,use_channels,:],torch.cat([test_y_1,test_y_2],dim=0))
    else:
        test_dataset = eeg_dataset(torch.cat([test_x_1,test_x_2],dim=0),torch.cat([test_y_1,test_y_2],dim=0))

    source_train_x = []
    source_train_y = []
    source_train_s = []
    
    source_valid_x = []
    source_valid_y = []
    source_valid_s = []
    subject_id = 0
    for i in range(1,10):
        if i == sub:
            continue
        train_path = os.path.join(data_path,r'sub{}_train/Data.mat'.format(i))
        train_data = sio.loadmat(train_path)
    
        test_path = os.path.join(data_path,r'sub{}_test/Data.mat'.format(i))
        test_data = sio.loadmat(test_path)
        if is_few_EA is True:
            session_1_x = EA(train_data['x_data'],R)
        else:
            session_1_x = train_data['x_data']

        session_1_y = train_data['y_data'].reshape(-1)

        train_x,valid_x,train_y,valid_y = train_test_split(session_1_x,session_1_y,test_size = 0.1,stratify = session_1_y)
        
        source_train_x.extend(train_x)
        source_train_y.extend(train_y)
        source_train_s.append(torch.ones((len(train_y),))*subject_id)

        source_valid_x.extend(valid_x)
        source_valid_y.extend(valid_y)
        source_valid_s.append(torch.ones((len(valid_y),))*subject_id)

        if is_few_EA is True:
            session_2_x = EA(test_data['x_data'],R)
        else:
            session_2_x = test_data['x_data']

        session_2_y = test_data['y_data'].reshape(-1)

        train_x,valid_x,train_y,valid_y = train_test_split(session_2_x,session_2_y,test_size = 0.1,stratify = session_2_y)
        
        source_train_x.extend(train_x)
        source_train_y.extend(train_y)
        source_train_s.append(torch.ones((len(train_y),))*subject_id)

        source_valid_x.extend(valid_x)
        source_valid_y.extend(valid_y)
        source_valid_s.append(torch.ones((len(valid_y),))*subject_id)
        subject_id+=1
    
    source_train_x = torch.FloatTensor(np.array(source_train_x))
    source_train_y = torch.LongTensor(np.array(source_train_y))
    source_train_s = torch.cat(source_train_s, dim=0)

    source_valid_x = torch.FloatTensor(np.array(source_valid_x))
    source_valid_y = torch.LongTensor(np.array(source_valid_y))
    source_valid_s = torch.cat(source_valid_s, dim=0)
    
    if target_sample>0:
        source_train_x = temporal_interpolation(source_train_x, target_sample, use_avg=use_avg)
        source_valid_x = temporal_interpolation(source_valid_x, target_sample, use_avg=use_avg)
        
    if use_channels is not None:
        train_dataset = eeg_dataset(source_train_x[:,use_channels,:],source_train_y,source_train_s)
    else:
        train_dataset = eeg_dataset(source_train_x,source_train_y,source_train_s)
    
    if use_channels is not None:
        valid_datset = eeg_dataset(source_valid_x[:,use_channels,:],source_valid_y,source_valid_s)
    else:
        valid_datset = eeg_dataset(source_valid_x,source_valid_y,source_valid_s)
    
    return train_dataset,valid_datset,test_dataset


class CLDrive_Dataset(Dataset):
    def __init__(self, data, labels, subject_ids=None, normalize_by_subject=True, scaler_type='zscore'):
        """
        Args:
            data: (N, 4, 2000) numpy array
            labels: (N,) numpy array
            subject_ids: (N,) numpy array, 每个样本对应的受试者ID
            normalize_by_subject: 是否按受试者归一化
            scaler_type: 'zscore' 或 'robust'
        """
        self.data = data
        self.labels = labels
        self.subject_ids = subject_ids
        self.normalize_by_subject = normalize_by_subject
        self.scaler_type = scaler_type
        
        # 如果按受试者归一化，计算每个受试者的统计量
        if normalize_by_subject and subject_ids is not None:
            from sklearn.preprocessing import StandardScaler, RobustScaler
            self.subject_scalers = {}
            unique_subjects = np.unique(subject_ids)
            
            for subject_id in unique_subjects:
                subject_mask = (subject_ids == subject_id)
                subject_data = data[subject_mask]  # (M, 4, 2000)
                
                # 计算该受试者所有样本的统计量（按通道）
                # 将数据reshape为 (M*2000, 4) 以便计算每个通道的统计量
                subject_data_reshaped = subject_data.transpose(0, 2, 1).reshape(-1, 4)  # (M*2000, 4)
                
                if scaler_type == 'zscore':
                    scaler = StandardScaler()
                else:  # robust
                    scaler = RobustScaler()
                
                scaler.fit(subject_data_reshaped)
                self.subject_scalers[subject_id] = scaler
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        data = self.data[idx].copy()  # (4, 2000)
        label = self.labels[idx]
        
        # 如果按受试者归一化，应用归一化
        if self.normalize_by_subject and self.subject_ids is not None:
            subject_id = self.subject_ids[idx]
            if subject_id in self.subject_scalers:
                scaler = self.subject_scalers[subject_id]
                # 将数据reshape为 (2000, 4) 以便归一化
                data_reshaped = data.T  # (2000, 4)
                data_normalized = scaler.transform(data_reshaped)
                data = data_normalized.T  # (4, 2000)
        
        return torch.tensor(data, dtype=torch.float32), torch.tensor(label, dtype=torch.long)

def create_CLDrive_Dataset(processed_file, normalize_by_subject=True, scaler_type='zscore'):
    """
    从预处理文件中加载CL-Drive数据集
    
    Args:
        processed_file: 预处理文件路径
        normalize_by_subject: 是否按受试者归一化（消除受试者间幅值差异）
        scaler_type: 'zscore' 或 'robust'
    
    Returns:
        dataset: CLDrive_Dataset对象
        subject_ids: 受试者ID数组
    """
    with open(processed_file, 'rb') as f:
        data_dict = pickle.load(f)
    
    data = data_dict['data']  # (N, 4, 2000)
    labels = data_dict['labels']  # (N,)
    subject_ids = data_dict['subject_ids']  # (N,)
    
    dataset = CLDrive_Dataset(data, labels, subject_ids, normalize_by_subject, scaler_type)
    return dataset, subject_ids

if __name__ == '__main__':
    # dataset_seed_V = create_SEEDV_Dataset(path='../Dataset/SEED_V/200hz_data')
    # dataset_seed = create_SEED_Dataset(path='../Dataset/SEED/Segments')
    # print(len(dataset_seed_V), len(dataset_seed))
    # dataset = dataset_seed_V

    train_dataset, eval_dataset = create_TUEV_Dataset()

    # dataset = create_TUAB_Dataset()
    print(len(train_dataset), len(eval_dataset))
    dataloader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    for data, label in dataloader:
        print(data.shape, label)
        break