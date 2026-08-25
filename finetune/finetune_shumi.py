import os
import numpy as np
import torch
import torch.nn as nn
from torch.nn.functional import softmax
import torch.optim as optim
from torch.utils.data import DataLoader, random_split, Subset, TensorDataset
from collections import defaultdict
import argparse
import logging
from glob import glob
import random
from accelerate import Accelerator
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix, ConfusionMatrixDisplay, balanced_accuracy_score, f1_score, cohen_kappa_score
import matplotlib.pyplot as plt
from torch.optim.lr_scheduler import OneCycleLR
from imblearn.over_sampling import SMOTE
from model import EEG_DiT_models
from Dataset import create_PhysioNet_Dataset

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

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

# 设置随机种子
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
        # self.layer_norm = vit_encoder.patch_embed.layer_norm
        # self.gelu = vit_encoder.patch_embed.gelu
        
        # pretrained_pos_embed = vit_encoder.patch_embed.pos_embed.data
        # old_num_patches, dim = pretrained_pos_embed.shape
        # new_num_patches = in_channels * (signal_length // patch_size)
        # # reshape to (1, dim, old_num_patches) for interpolate
        # pos = pretrained_pos_embed.transpose(0, 1).unsqueeze(0)   # (1, D, old)

        # # interpolate
        # pos_interp = torch.nn.functional.interpolate(
        #     pos, size=new_num_patches, mode="linear", align_corners=False
        # )

        # # back to (new_num_patches, dim)
        # pos_interp = pos_interp.squeeze(0).transpose(0, 1)  # (new, D)
        # self.pos_embed = nn.Parameter(pos_interp)

        self.pos_embed = nn.Parameter(torch.randn(in_channels * (signal_length // patch_size), emb_size)) # , requires_grad=False
        # self.channel_pos_embed = nn.Parameter(torch.randn(in_channels, emb_size)) # 每个通道一个额外的位置编码
        # self.initialize_pos_embed()

    def initialize_pos_embed(self):
        pos_embed = get_1d_sincos_pos_embed(self.pos_embed.shape[-1], np.arange(self.pos_embed.shape[0]))
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float())

    def forward(self, x):
        B, C, L = x.shape  # B: batch size, C: channels, L: signal length
        tokens = []
        for i in range(C):
            channel_tokens = self.proj(x[:, i:i+1, :]).flatten(2).transpose(1, 2)  # (B, num_patches, emb_size)
            # channel_tokens = self.layer_norm(channel_tokens)  # 对每个通道进行归一化
            # channel_tokens = self.gelu(channel_tokens)  # GELU 激活
            # channel_tokens = channel_tokens + self.channel_pos_embed[i]
            tokens.append(channel_tokens)
        x = torch.cat(tokens, dim=1)  # (B, num_patches * C, emb_size)
        x = x + self.pos_embed  # (B, num_patches * C, emb_size)
        return x
# 和 EEG_Encoder_ViT 中的 EEG_ViT 一样，只是加了一个线性分类头
class EEG_Classifier(nn.Module):
    def __init__(self, vit_encoder, input_size, in_channels, segment_size, num_classes):
        super(EEG_Classifier, self).__init__()
        self.patch_embed = PatchEmbedding(vit_encoder, in_channels, segment_size, 512, input_size)
        self.transformer = vit_encoder.transformer
        # 将 embedding 特征映射到分类空间
        self.mlp_head = nn.Linear(512, num_classes)
        self.norm = nn.LayerNorm(512)

    def forward(self, x):
        x = self.patch_embed(x)
        if isinstance(self.transformer, nn.Sequential):
            x = self.transformer(x)
        else:
            # 如果 self.transformer 是预训练模型的 encoder，我们需要提取 last_hidden_state
            x = self.transformer(x).last_hidden_state
        x = self.norm(x)
        x = x.mean(dim=1)
        x = self.mlp_head(x)
        return x
# 当数据集类别不平衡时，计算类别权重
def compute_class_weights(dataset):
    """
    计算类别权重
    :param dataset: 数据集
    :return: 类别权重张量
    """
    labels = [label.item() for _, label in dataset]  # 确保 label 是整数
    # labels = [label for _, label in dataset]  # 确保 label 是整数
    class_counts = np.bincount(labels)
    class_weights = 1.0 / class_counts
    class_weights = class_weights / class_weights.sum() * len(class_counts)
    return torch.tensor(class_weights, dtype=torch.float32)

def balance_subset(dataset, fraction):
    """
    选取各标签尽量平衡的数据子集
    :param dataset: 数据集
    :param fraction: 选取的比例
    :return: 平衡子集
    """
    label_to_indices = defaultdict(list)
    for idx, (_, label) in enumerate(dataset):
        label_to_indices[label.item()].append(idx)

    balanced_indices = []
    for label, indices in label_to_indices.items():
        n_samples = int(len(indices) * fraction)
        balanced_indices.extend(indices[:n_samples])

    return Subset(dataset, balanced_indices)
# 利用 SMOTE 算法 在特征空间中生成新样本，解决类别不平衡问题。
# SMOTE 会根据少数类样本邻域生成合成样本，而非简单复制。
def smote_oversample_dataset(dataset, sampling_strategy='auto'):
    """
    通过SMOTE过采样使数据集平衡
    :param dataset: 数据集
    :param sampling_strategy: 过采样策略
    :return: 过采样后的数据集
    """
    data, labels = zip(*[(data, label) for data, label in dataset])
    data = np.array([d.numpy() if isinstance(d, torch.Tensor) else d for d in data])
    labels = np.array(labels)

    smote = SMOTE(sampling_strategy=sampling_strategy)
    data_resampled, labels_resampled = smote.fit_resample(data.reshape(len(data), -1), labels)

    data_resampled = torch.tensor(data_resampled).view(-1, *data.shape[1:])
    labels_resampled = torch.tensor(labels_resampled)

    return TensorDataset(data_resampled, labels_resampled)


def main(args):
    accelerator = Accelerator()
    device = accelerator.device
    print(f"Device: {device}")

    # 设置随机种子
    seed = args.seed
    set_seed(seed)

    # 加载数据集
    TUEV_path = '/data3/wenkr/EEGDM/SHU_MI/preprocessed'
    train_data, val_data, test_data = create_PhysioNet_Dataset(TUEV_path)
    # val_data = test_data
    # val_data, test_data = test_data, val_data

    # # 过采样
    # train_data = smote_oversample_dataset(train_data)

    # 仅选取10%的训练数据用于训练
    # train_data = balance_subset(train_data, 0.1)
    
    print('train_size:', len(train_data), 'val_size:', len(val_data), 'test_size:', len(test_data))
    
    train_loader = DataLoader(train_data, batch_size=64, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_data, batch_size=64, shuffle=False, num_workers=4)
    test_loader = DataLoader(test_data, batch_size=64, shuffle=False, num_workers=4)

    # 计算类别权重
    class_weights = compute_class_weights(train_data)
    class_weights = class_weights.to(device)

    # Setup an experiment folder:
    if accelerator.is_main_process:
        os.makedirs(args.results_dir, exist_ok=True)  # Make results folder (holds all experiment subfolders)
        experiment_index = len(glob(f"{args.results_dir}/*"))
        model_string_name = 'EEG_DiT'
        experiment_dir = f"{args.results_dir}/{experiment_index:03d}-{model_string_name}"  # Create an experiment folder
        checkpoint_dir = f"{experiment_dir}/checkpoints"  # Stores saved model checkpoints
        os.makedirs(checkpoint_dir, exist_ok=True)
        logger = create_logger(experiment_dir)
        logger.info(f"Experiment directory created at {experiment_dir}")

    # 加载模型
    model = EEG_DiT_models['EEG_DiT_large'](input_size=6000, in_channels=19, segment_size=200, Encoder_type='EEG_ViT_large')
    ckpt_path = args.ckpt
    # state_dict = torch.load(ckpt_path, map_location=device, weights_only=False)['model']
    # model.load_state_dict(state_dict)
    vit_encoder = model.y_embedder.vit_encoder  # 只提取 encoder 模块
    Classifier = EEG_Classifier(vit_encoder, input_size=800, in_channels=32, segment_size=200, num_classes=2)
    # for param in Classifier.transformer.parameters():
    #     param.requires_grad = False
    Classifier = Classifier.to(device)

    del model  # 删除原始模型，释放内存
    torch.cuda.empty_cache()

    # # 线性探测
    # for param in Classifier.transformer.parameters():
    #     param.requires_grad = False

    if accelerator.is_main_process:
        logger.info(f"Model loaded from {ckpt_path}")
        # 计算并打印模型的总参数量
        total_params = sum(p.numel() for p in Classifier.parameters())
        logger.info(f"Model has {total_params:,} parameters")
        logger.info(f"Model has {sum(p.numel() for p in Classifier.parameters() if p.requires_grad):,} trainable parameters")

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.AdamW(Classifier.parameters(), lr=1e-5, weight_decay=0.1, betas=(0.9, 0.99)) # weight_decay=0.05
    scheduler = OneCycleLR(optimizer, max_lr=3e-5, epochs=args.epochs, steps_per_epoch=len(train_loader), final_div_factor=5, pct_start=0.2) #

    Classifier, optimizer, scheduler, train_loader, val_loader, test_loader = accelerator.prepare(Classifier, optimizer, scheduler, train_loader, val_loader, test_loader)

    best_val_acc = 0.0
    best_model_path = None
    best_epoch = 0

    if accelerator.is_main_process:
        logger.info("Training for {} epochs".format(args.epochs))
    for epoch in range(args.epochs):
        # 训练
        if accelerator.is_main_process:
            logger.info(f"Epoch {epoch + 1}/{args.epochs}")
        Classifier.train()
        running_loss = 0.0
        all_labels = []
        all_predictions = []
        for i, (data, label) in enumerate(train_loader):
            data, label = data.to(device).float(), label.to(device).long()
            # print(data.shape)
            label = label.squeeze() # 化为1D张量
            optimizer.zero_grad()
            output = Classifier(data)
            loss = criterion(output, label)

            accelerator.backward(loss)
            optimizer.step()
            scheduler.step()

            running_loss += loss.item()
            _, predicted = torch.max(output.data, 1)
            all_labels.extend(label.cpu().numpy())
            all_predictions.extend(predicted.cpu().numpy())

        avg_loss = running_loss / len(train_loader)
        balanced_acc = balanced_accuracy_score(all_labels, all_predictions) * 100
        if accelerator.is_main_process:
            logger.info(f"Train Loss: {avg_loss:.4f}, Accuracy: {balanced_acc:.2f}%")

        # 验证集评估
        Classifier.eval()
        all_labels = []
        all_predictions = []
        with torch.no_grad():
            for data, label in val_loader:
                data, label = data.to(device).float(), label.to(device).long()
                label = label.squeeze() # 化为1D张量
                output = Classifier(data)
                _, predicted = torch.max(output.data, 1)
                all_labels.extend(label.cpu().numpy())
                all_predictions.extend(predicted.cpu().numpy())
        
        if accelerator.is_main_process:
            val_balanced_acc = balanced_accuracy_score(all_labels, all_predictions) * 100
            logger.info(f"Validation Accuracy: {val_balanced_acc:.2f}%")

            # 保存验证集上效果最好的模型
            if val_balanced_acc > best_val_acc:
                best_val_acc = val_balanced_acc
                best_model_path = checkpoint_dir + f'/best_model.pth'
                best_epoch = epoch + 1
                torch.save(Classifier.state_dict(), best_model_path)
                logger.info(f"Model saved at {best_model_path}")

    # 测试集评估
    if best_model_path:
        Classifier.load_state_dict(torch.load(best_model_path))
    Classifier.eval()
    all_labels = []
    all_predictions = []
    all_probs = []
    with torch.no_grad():
        for data, label in test_loader:
            data, label = data.to(device).float(), label.to(device).long()
            output = Classifier(data)
            label = label.squeeze() # 化为1D张量
            probs = softmax(output, dim=1)[:, 1]
            _, predicted = torch.max(output.data, 1)
            all_labels.extend(label.cpu().numpy())
            all_predictions.extend(predicted.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    if accelerator.is_main_process:
        test_balanced_acc = balanced_accuracy_score(all_labels, all_predictions) * 100
        auroc = roc_auc_score(all_labels, all_probs)
        auc_pr = average_precision_score(all_labels, all_probs)
        
        logger.info(f"Test Accuracy: {test_balanced_acc:.2f}%")
        logger.info(f"AUROC: {auroc:.4f}")
        logger.info(f"AUC-PR: {auc_pr:.4f}")
        logger.info(f"Best model was from epoch {best_epoch}")

        # 绘制混淆矩阵
        cm = confusion_matrix(all_labels, all_predictions, normalize='true')
        disp = ConfusionMatrixDisplay(confusion_matrix=cm)
        disp.plot(cmap=plt.cm.Blues)
        plt.title(f'Confusion Matrix on Test Set')
        plt.savefig(experiment_dir + '/confusion_matrix_test.png')
        plt.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--results_dir', type=str, default='/data3/wenkr/finetune_results_shumi')
    parser.add_argument('--ckpt', type=str, default='/data3/liyh/pretrain_results/003-EEG_DiT/checkpoints/0320000.pt')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--seed', type=int, default=2)
    args = parser.parse_args()
    main(args)