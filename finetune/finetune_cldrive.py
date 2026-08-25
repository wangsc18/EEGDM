import os
import numpy as np
import torch
import torch.nn as nn
from torch.nn.functional import softmax
import torch.optim as optim
from torch.utils.data import DataLoader, Subset, Dataset
from collections import defaultdict
import argparse
import logging
from glob import glob
import random
from accelerate import Accelerator
from sklearn.metrics import balanced_accuracy_score, f1_score, cohen_kappa_score
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from torch.optim.lr_scheduler import OneCycleLR, CosineAnnealingLR, ReduceLROnPlateau, LambdaLR
from model import EEG_DiT_models
from Dataset import create_CLDrive_Dataset
from Augmentation import add_gaussian_noise, add_random_scaling, smooth_time_mask, add_random_shift

# 从 finetune_tuab.py 复制的函数，避免导入依赖
def create_logger(logging_dir):
    """
    Create a logger that writes to a log file and stdout.
    """
    logging.basicConfig(
        level=logging.INFO,
        format='[\033[34m%(asctime)s\033[0m] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        handlers=[logging.StreamHandler(), logging.FileHandler(f"{logging_dir}/log.txt")]
    )
    logger = logging.getLogger(__name__)
    return logger

def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def get_1d_sincos_pos_embed(embed_dim, pos):
    """
    embed_dim: output dimension for each position
    pos: a list of positions to be encoded: size (M,)
    out: (M, D)
    """
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.
    omega = 1. / 10000**omega  # (D/2,)

    pos = pos.reshape(-1)  # (M,)
    out = np.einsum('m,d->md', pos, omega)  # (M, D/2), outer product

    emb_sin = np.sin(out)  # (M, D/2)
    emb_cos = np.cos(out)  # (M, D/2)

    emb = np.concatenate([emb_sin, emb_cos], axis=1)  # (M, D)
    return emb

class PatchEmbedding(nn.Module):
    def __init__(self, vit_encoder, in_channels, patch_size, emb_size, signal_length):
        super(PatchEmbedding, self).__init__()
        self.patch_size = patch_size
        self.signal_length = signal_length
        self.emb_size = emb_size
        self.proj = vit_encoder.patch_embed.proj
        
        # 获取预训练模型的patch_size（从proj层的kernel_size）
        pretrained_patch_size = self.proj.kernel_size[0]
        
        # 计算实际会产生的token数量
        # 使用预训练模型的patch_size来计算
        num_patches_per_channel = signal_length // pretrained_patch_size
        total_tokens = in_channels * num_patches_per_channel
        
        self.pos_embed = nn.Parameter(torch.randn(total_tokens, emb_size))

    def initialize_pos_embed(self):
        pos_embed = get_1d_sincos_pos_embed(self.pos_embed.shape[-1], np.arange(self.pos_embed.shape[0]))
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float())

    def forward(self, x):
        B, C, L = x.shape  # B: batch size, C: channels, L: signal length
        tokens = []
        for i in range(C):
            channel_tokens = self.proj(x[:, i:i+1, :]).flatten(2).transpose(1, 2)  # (B, num_patches, emb_size)
            tokens.append(channel_tokens)
        x = torch.cat(tokens, dim=1)  # (B, num_patches * C, emb_size)
        x = x + self.pos_embed  # (B, num_patches * C, emb_size)
        return x

class AttentionPooling(nn.Module):
    """注意力池化，替代简单的mean pooling"""
    def __init__(self, embed_dim):
        super(AttentionPooling, self).__init__()
        self.attention = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.Tanh(),
            nn.Linear(embed_dim // 2, 1)
        )
    
    def forward(self, x):
        # x: (B, N, D) where N is number of tokens, D is embed_dim
        attn_weights = self.attention(x)  # (B, N, 1)
        attn_weights = torch.softmax(attn_weights, dim=1)
        pooled = torch.sum(attn_weights * x, dim=1)  # (B, D)
        return pooled

class EEG_Classifier(nn.Module):
    def __init__(self, vit_encoder, input_size, in_channels, segment_size, num_classes, dropout=0.1, use_attention_pool=True):
        super(EEG_Classifier, self).__init__()
        self.patch_embed = PatchEmbedding(vit_encoder, in_channels, segment_size, 512, input_size)
        self.transformer = vit_encoder.transformer
        # 添加Dropout减少过拟合
        self.dropout1 = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(512)
        
        # 使用注意力池化或平均池化
        self.use_attention_pool = use_attention_pool
        if use_attention_pool:
            self.attention_pool = AttentionPooling(512)
        else:
            self.attention_pool = None
        
        # 改进的分类头：使用多层MLP
        self.mlp_head = nn.Sequential(
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.patch_embed(x)
        if isinstance(self.transformer, nn.Sequential):
            x = self.transformer(x)
        else:
            # 如果 self.transformer 是预训练模型的 encoder，我们需要提取 last_hidden_state
            x = self.transformer(x).last_hidden_state
        x = self.norm(x)
        
        # 使用注意力池化或平均池化
        if self.use_attention_pool:
            x = self.attention_pool(x)
        else:
            x = x.mean(dim=1)
        
        x = self.dropout1(x)  # 添加Dropout
        x = self.mlp_head(x)
        return x

class LabelSmoothingCrossEntropy(nn.Module):
    """Label Smoothing Cross Entropy Loss"""
    def __init__(self, smoothing=0.1, weight=None):
        super(LabelSmoothingCrossEntropy, self).__init__()
        self.smoothing = smoothing
        self.weight = weight

    def forward(self, pred, target):
        log_prob = torch.nn.functional.log_softmax(pred, dim=-1)
        nll_loss = -log_prob.gather(dim=-1, index=target.unsqueeze(1)).squeeze(1)
        smooth_loss = -log_prob.mean(dim=-1)
        loss = (1.0 - self.smoothing) * nll_loss + self.smoothing * smooth_loss
        
        if self.weight is not None:
            loss = loss * self.weight[target]
        
        return loss.mean()

class AugmentedDataset(Dataset):
    """带数据增强的数据集"""
    def __init__(self, dataset, augment=True, augment_prob=0.5):
        self.dataset = dataset
        self.augment = augment
        self.augment_prob = augment_prob

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        data, label = self.dataset[idx]
        
        if self.augment and random.random() < self.augment_prob:
            # 转换为numpy进行增强
            if torch.is_tensor(data):
                data_np = data.numpy().copy()  # (4, 2000)
            else:
                data_np = data.copy()
            
            # 检查原始数据是否有NaN或Inf
            if np.isnan(data_np).any() or np.isinf(data_np).any():
                # 如果原始数据有问题，直接返回
                return data, label
            
            # 随机选择一种增强方法（避免组合导致的问题）
            aug_method = random.choice(['noise', 'scaling', 'mask'])
            
            try:
                if aug_method == 'noise':
                    data_np = add_gaussian_noise(data_np, noise_factor=0.03)  # 降低噪声强度
                elif aug_method == 'scaling':
                    data_np = add_random_scaling(data_np, min_scale=0.95, max_scale=1.05)  # 更小的缩放范围
                elif aug_method == 'mask':
                    # 检查数据长度是否足够
                    if data_np.shape[1] >= 400:  # 确保有足够的长度
                        data_np = smooth_time_mask(data_np, mask_length=0.2, transition_width=0.05)  # 更短的掩码
                
                # 检查增强后是否有NaN或Inf
                if np.isnan(data_np).any() or np.isinf(data_np).any():
                    # 如果增强后有问题，使用原始数据
                    data_np = data.numpy() if torch.is_tensor(data) else data
            except Exception as e:
                # 如果增强失败，使用原始数据
                data_np = data.numpy() if torch.is_tensor(data) else data
            
            data = torch.tensor(data_np, dtype=torch.float32)
        
        return data, label

def compute_class_weights(dataset, method='balanced'):
    """
    计算类别权重
    :param dataset: 数据集（Subset或Dataset）
    :param method: 'balanced' 或 'inverse'，balanced使用sklearn的balanced方法
    :return: 类别权重张量
    """
    # 处理Subset类型的数据集
    if isinstance(dataset, Subset):
        labels = []
        for i in dataset.indices:
            _, label = dataset.dataset[i]
            if torch.is_tensor(label):
                labels.append(label.item())
            else:
                labels.append(int(label))
    else:
        labels = []
        for i in range(len(dataset)):
            _, label = dataset[i]
            if torch.is_tensor(label):
                labels.append(label.item())
            else:
                labels.append(int(label))
    
    class_counts = np.bincount(labels)
    n_samples = len(labels)
    n_classes = len(class_counts)
    
    if method == 'balanced':
        # 使用sklearn的balanced方法：n_samples / (n_classes * np.bincount(y))
        class_weights = n_samples / (n_classes * class_counts.astype(float))
    else:
        # 使用inverse方法
        class_weights = 1.0 / (class_counts.astype(float) + 1e-6)
        class_weights = class_weights / class_weights.sum() * n_classes
    
    return torch.tensor(class_weights, dtype=torch.float32)

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

def create_folds_by_sample(dataset, labels, n_splits=10, random_state=42):
    """
    按样本划分10折交叉验证（使用StratifiedKFold保持类别分布）
    返回每折的训练和测试索引
    """
    kfold = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    folds = []
    
    # 生成fold
    for train_indices, test_indices in kfold.split(np.arange(len(dataset)), labels):
        folds.append((train_indices, test_indices))
    
    return folds

def train_fold(model, train_loader, val_loader, device, args, fold_idx, logger, class_weights=None):
    """训练一个fold"""
    # 使用Label Smoothing + 类别权重
    if class_weights is not None:
        criterion = LabelSmoothingCrossEntropy(smoothing=args.label_smoothing, weight=class_weights.to(device))
    else:
        criterion = LabelSmoothingCrossEntropy(smoothing=args.label_smoothing)
    
    # 使用更小的初始学习率，更稳定的训练
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.999))
    
    # 使用ReduceLROnPlateau，根据验证准确率自动调整学习率
    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3, verbose=False, min_lr=args.lr * 0.01)
    
    model.train()
    
    best_val_acc = 0.0
    best_model_state = None
    patience_counter = 0
    patience = args.patience if hasattr(args, 'patience') else 5
    
    for epoch in range(args.epochs):
        # 训练
        model.train()
        running_loss = 0.0
        num_batches = 0
        for data, label in train_loader:
            data, label = data.to(device).float(), label.to(device).long()
            label = label.squeeze()
            
            # 检查数据是否有NaN
            if torch.isnan(data).any() or torch.isinf(data).any():
                if logger:
                    logger.warning("发现NaN或Inf值，跳过该batch")
                continue
            
            optimizer.zero_grad()
            output = model(data)
            
            # 检查输出是否有NaN
            if torch.isnan(output).any() or torch.isinf(output).any():
                if logger:
                    logger.warning("模型输出包含NaN或Inf，跳过该batch")
                continue
            
            loss = criterion(output, label)
            
            # 检查损失是否为NaN
            if torch.isnan(loss) or torch.isinf(loss):
                if logger:
                    logger.warning("损失为NaN或Inf，跳过该batch")
                continue
            
            loss.backward()
            
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            running_loss += loss.item()
            num_batches += 1
        
        avg_loss = running_loss / max(num_batches, 1)
        
        # 验证
        model.eval()
        all_labels = []
        all_predictions = []
        with torch.no_grad():
            for data, label in val_loader:
                data, label = data.to(device).float(), label.to(device).long()
                label = label.squeeze()
                output = model(data)
                _, predicted = torch.max(output.data, 1)
                all_labels.extend(label.cpu().numpy())
                all_predictions.extend(predicted.cpu().numpy())
        
        val_acc = balanced_accuracy_score(all_labels, all_predictions) * 100
        current_lr = optimizer.param_groups[0]['lr']
        
        # 根据验证准确率调整学习率
        scheduler.step(val_acc)
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = model.state_dict().copy()
            patience_counter = 0
        else:
            patience_counter += 1
        
        if logger:
            logger.info(f"Fold {fold_idx}, Epoch {epoch+1}/{args.epochs}, "
                       f"Train Loss: {avg_loss:.4f}, Val Acc: {val_acc:.2f}%, LR: {current_lr:.6f}, "
                       f"Best Val Acc: {best_val_acc:.2f}%, Patience: {patience_counter}/{patience}")
        
        # 早停机制
        if patience_counter >= patience:
            if logger:
                logger.info(f"Early stopping at epoch {epoch+1} due to no improvement for {patience} epochs")
            break
    
    # 加载最佳模型
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    return model

def evaluate_fold(model, test_loader, device):
    """评估一个fold"""
    model.eval()
    all_labels = []
    all_predictions = []
    
    with torch.no_grad():
        for data, label in test_loader:
            data, label = data.to(device).float(), label.to(device).long()
            label = label.squeeze()
            output = model(data)
            _, predicted = torch.max(output.data, 1)
            all_labels.extend(label.cpu().numpy())
            all_predictions.extend(predicted.cpu().numpy())
    
    # 计算指标
    balanced_acc = balanced_accuracy_score(all_labels, all_predictions)
    kappa = cohen_kappa_score(all_labels, all_predictions)
    weighted_f1 = f1_score(all_labels, all_predictions, average='weighted')
    
    return balanced_acc, kappa, weighted_f1

def main(args):
    accelerator = Accelerator()
    device = accelerator.device
    print(f"Device: {device}")
    
    # 设置随机种子
    set_seed(args.seed)
    
    # 加载数据集
    processed_file = args.processed_file
    dataset, subject_ids = create_CLDrive_Dataset(processed_file)
    
    print(f"数据集大小: {len(dataset)}")
    print(f"被试者数: {len(np.unique(subject_ids))}")
    
    # 获取所有标签用于分层划分
    all_labels = []
    for i in range(len(dataset)):
        _, label = dataset[i]
        if torch.is_tensor(label):
            all_labels.append(label.item())
        else:
            all_labels.append(int(label))
    all_labels = np.array(all_labels)
    
    # 创建10折交叉验证（按样本划分，使用StratifiedKFold保持类别分布）
    folds = create_folds_by_sample(dataset, all_labels, n_splits=10, random_state=args.seed)
    
    # 存储所有fold的结果
    all_balanced_acc = []
    all_kappa = []
    all_weighted_f1 = []
    
    # Setup experiment folder
    if accelerator.is_main_process:
        os.makedirs(args.results_dir, exist_ok=True)
        experiment_index = len(glob(f"{args.results_dir}/*"))
        model_string_name = 'EEG_DiT_CLDrive_Improved'
        experiment_dir = f"{args.results_dir}/{experiment_index:03d}-{model_string_name}"
        checkpoint_dir = f"{experiment_dir}/checkpoints"
        os.makedirs(checkpoint_dir, exist_ok=True)
        logger = create_logger(experiment_dir)
        logger.info(f"Experiment directory created at {experiment_dir}")
        logger.info(f"使用按样本划分的10折交叉验证（StratifiedKFold）")
        logger.info(f"改进：数据增强、多层MLP分类头、Label Smoothing、注意力池化")
    else:
        logger = None
    
    # 加载预训练模型
    pretrained_model = EEG_DiT_models['EEG_DiT_large'](
        input_size=6000, in_channels=19, segment_size=200, Encoder_type='EEG_ViT_large'
    )
    ckpt_path = args.ckpt
    state_dict = torch.load(ckpt_path, map_location=device, weights_only=False)['model']
    pretrained_model.load_state_dict(state_dict)
    vit_encoder = pretrained_model.y_embedder.vit_encoder
    
    del pretrained_model
    torch.cuda.empty_cache()
    
    if logger:
        logger.info(f"预训练模型加载自: {ckpt_path}")
    
    # 10折交叉验证
    for fold_idx, (train_indices, test_indices) in enumerate(folds):
        if logger:
            logger.info(f"\n{'='*50}")
            logger.info(f"Fold {fold_idx + 1}/10")
            logger.info(f"训练样本数: {len(train_indices)}, 测试样本数: {len(test_indices)}")
        
        # 从训练集中划分验证集（20%）
        train_labels = all_labels[train_indices]
        train_indices_final, val_indices = train_test_split(
            train_indices, test_size=0.2, random_state=args.seed, stratify=train_labels
        )
        
        # 创建数据加载器（训练集使用数据增强）
        train_dataset = Subset(dataset, train_indices_final)
        val_dataset = Subset(dataset, val_indices)
        test_dataset = Subset(dataset, test_indices)
        
        # 训练集使用数据增强
        train_dataset_aug = AugmentedDataset(train_dataset, augment=True, augment_prob=args.augment_prob)
        
        train_loader = DataLoader(train_dataset_aug, batch_size=args.batch_size, shuffle=True, num_workers=4)
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)
        test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)
        
        # 计算类别权重（处理类别不平衡）- 使用balanced方法
        class_weights = compute_class_weights(train_dataset, method='balanced')
        if logger:
            labels = []
            for i in range(len(train_dataset)):
                _, label = train_dataset[i]
                labels.append(label.item() if torch.is_tensor(label) else int(label))
            class_counts = np.bincount(labels)
            logger.info(f"类别分布: {class_counts}, 类别权重: {class_weights.numpy()}")
        
        # 创建模型（每个fold重新创建）
        # 注意：需要重新创建vit_encoder的副本，因为PatchEmbedding会修改位置编码
        from copy import deepcopy
        vit_encoder_copy = deepcopy(vit_encoder)
        
        model = EEG_Classifier(
            vit_encoder_copy, 
            input_size=2000,  # 10秒 * 200Hz (下采样后)
            in_channels=4,    # 4个通道
            segment_size=200, # patch_size，与预训练模型一致（200时间点=1秒@200Hz）
            num_classes=3,    # 3分类
            dropout=args.dropout if hasattr(args, 'dropout') else 0.1,  # 添加Dropout
            use_attention_pool=args.use_attention_pool if hasattr(args, 'use_attention_pool') else True  # 使用注意力池化
        )
        model = model.to(device)
        
        # 初始化位置编码
        model.patch_embed.initialize_pos_embed()
        
        # 训练
        model = train_fold(model, train_loader, val_loader, device, args, fold_idx + 1, logger, class_weights)
        
        # 测试
        balanced_acc, kappa, weighted_f1 = evaluate_fold(model, test_loader, device)
        
        all_balanced_acc.append(balanced_acc)
        all_kappa.append(kappa)
        all_weighted_f1.append(weighted_f1)
        
        if logger:
            logger.info(f"Fold {fold_idx + 1} 测试结果:")
            logger.info(f"  Balanced Accuracy: {balanced_acc:.4f}")
            logger.info(f"  Cohen's Kappa: {kappa:.4f}")
            logger.info(f"  Weighted F1: {weighted_f1:.4f}")
        
        # 清理
        del model
        torch.cuda.empty_cache()
    
    # 计算均值和标准差
    mean_balanced_acc = np.mean(all_balanced_acc)
    std_balanced_acc = np.std(all_balanced_acc)
    mean_kappa = np.mean(all_kappa)
    std_kappa = np.std(all_kappa)
    mean_weighted_f1 = np.mean(all_weighted_f1)
    std_weighted_f1 = np.std(all_weighted_f1)
    
    # 输出最终结果
    print("\n" + "="*60)
    print("10折交叉验证最终结果（改进版，按样本划分）:")
    print("="*60)
    print(f"Balanced Accuracy: {mean_balanced_acc:.4f} ± {std_balanced_acc:.4f}")
    print(f"Cohen's Kappa:     {mean_kappa:.4f} ± {std_kappa:.4f}")
    print(f"Weighted F1:       {mean_weighted_f1:.4f} ± {std_weighted_f1:.4f}")
    print("="*60)
    
    if logger:
        logger.info("\n" + "="*60)
        logger.info("10折交叉验证最终结果（改进版，按样本划分）:")
        logger.info("="*60)
        logger.info(f"Balanced Accuracy: {mean_balanced_acc:.4f} ± {std_balanced_acc:.4f}")
        logger.info(f"Cohen's Kappa:     {mean_kappa:.4f} ± {std_kappa:.4f}")
        logger.info(f"Weighted F1:       {mean_weighted_f1:.4f} ± {std_weighted_f1:.4f}")
        logger.info("="*60)
        
        # 保存详细结果
        results_file = os.path.join(experiment_dir, 'results.txt')
        with open(results_file, 'w') as f:
            f.write("10折交叉验证详细结果（改进版，按样本划分，StratifiedKFold）:\n")
            f.write("改进：数据增强、多层MLP分类头、Label Smoothing、注意力池化\n")
            f.write("="*60 + "\n")
            for i, (ba, k, f1) in enumerate(zip(all_balanced_acc, all_kappa, all_weighted_f1)):
                f.write(f"Fold {i+1}: BA={ba:.4f}, Kappa={k:.4f}, F1={f1:.4f}\n")
            f.write("="*60 + "\n")
            f.write(f"Mean ± Std:\n")
            f.write(f"Balanced Accuracy: {mean_balanced_acc:.4f} ± {std_balanced_acc:.4f}\n")
            f.write(f"Cohen's Kappa:     {mean_kappa:.4f} ± {std_kappa:.4f}\n")
            f.write(f"Weighted F1:       {mean_weighted_f1:.4f} ± {std_weighted_f1:.4f}\n")
        logger.info(f"详细结果已保存到: {results_file}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--results_dir', type=str, default='/home/liutong/EEGDM/results/cldrive')
    parser.add_argument('--ckpt', type=str, 
                       default='/data3/liyh/pretrain_results/003-EEG_DiT/checkpoints/0320000.pt')
    parser.add_argument('--processed_file', type=str,
                       default='/home/liutong/EEGDM/downstream/cl-drive/processed/cldrive_processed_improved.pkl')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--lr', type=float, default=5e-5, help='Learning rate (default: 5e-5)')
    parser.add_argument('--weight_decay', type=float, default=0.05, help='Weight decay (default: 0.05)')
    parser.add_argument('--patience', type=int, default=10, help='Early stopping patience (default: 10)')
    parser.add_argument('--dropout', type=float, default=0.2, help='Dropout rate (default: 0.2)')
    parser.add_argument('--label_smoothing', type=float, default=0.1, help='Label smoothing (default: 0.1)')
    parser.add_argument('--augment_prob', type=float, default=0.5, help='Data augmentation probability (default: 0.5)')
    parser.add_argument('--use_attention_pool', action='store_true', default=True, help='Use attention pooling instead of mean pooling')
    args = parser.parse_args()
    main(args)

