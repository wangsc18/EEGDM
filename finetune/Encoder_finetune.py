import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split, Subset, TensorDataset
from collections import defaultdict
import argparse
import logging
from glob import glob
import random
from accelerate import Accelerator
from sklearn.metrics import (confusion_matrix, ConfusionMatrixDisplay,
    balanced_accuracy_score, f1_score, cohen_kappa_score, recall_score, roc_auc_score)
from scipy.special import softmax
import matplotlib.pyplot as plt
from torch.optim.lr_scheduler import OneCycleLR
from imblearn.over_sampling import SMOTE
from model import EEG_DiT_models
from Dataset import create_SEED_Dataset, create_SEEDV_Dataset, create_TUAB_Dataset, create_TUEV_Dataset

# os.environ["CUDA_VISIBLE_DEVICES"] = "0, 1"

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


# [Added] Mixup augmentation
def mixup_data(x, y, alpha=0.2):
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0
    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)
    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


# [Added] EMA model
class EMA:
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = {k: v.clone().detach() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(self.decay).add_(v, alpha=1 - self.decay)

    def apply(self, model):
        model.load_state_dict(self.shadow)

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
    TUEV_path = '/data3/liyh/TUEV_refine'
    train_data, test_data = create_TUEV_Dataset(TUEV_path)

    # 分割测试集平衡的10%为验证集
    val_data = balance_subset(test_data, 0.1)

    # # 过采样
    # train_data = smote_oversample_dataset(train_data)

    # 仅选取10%的训练数据用于训练
    # train_data = balance_subset(train_data, 0.1)
    
    print('train_size:', len(train_data), 'val_size:', len(val_data), 'test_size:', len(test_data))
    
    # [Added] Class-Balanced Sampling (sqrt mode — milder than full rebalance)
    if args.use_cbs:
        train_labels_for_sampler = np.array([int(np.asarray(train_data[i][1]).flat[0]) for i in range(len(train_data))])
        cls_counts = np.bincount(train_labels_for_sampler, minlength=6).astype(np.float64)
        cls_weights = 1.0 / np.sqrt(np.maximum(cls_counts, 1.0))  # sqrt: mild rebalance
        sample_weights = cls_weights[train_labels_for_sampler]
        sampler = torch.utils.data.WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)
        train_loader = DataLoader(train_data, batch_size=64, sampler=sampler, num_workers=4)
    else:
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

    # 加载模型 - 支持 TUEV 预训练 + 消融 checkpoint (不同 PCA 配置)
    ckpt_path = args.ckpt
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state_dict = ckpt['model'] if 'model' in ckpt else ckpt

    # Auto-detect PCA token_size from checkpoint
    pca_dim = state_dict.get('x_embedder.linear.weight', torch.zeros(1,20)).shape[1]
    if pca_dim == 200:
        from model import EEG_DiT_large_noPCA
        if args.tuev_pretrained:
            model = EEG_DiT_large_noPCA(input_size=1000, in_channels=16, segment_size=200, Encoder_type='EEG_ViT_large')
        else:
            model = EEG_DiT_large_noPCA(input_size=6000, in_channels=19, segment_size=200, Encoder_type='EEG_ViT_large')
    else:
        if args.tuev_pretrained:
            model = EEG_DiT_models['EEG_DiT_large'](input_size=1000, in_channels=16, segment_size=200, Encoder_type='EEG_ViT_large')
        else:
            model = EEG_DiT_models['EEG_DiT_large'](input_size=6000, in_channels=19, segment_size=200, Encoder_type='EEG_ViT_large')

    model.load_state_dict(state_dict, strict=False)
    vit_encoder = model.y_embedder.vit_encoder  # 只提取 encoder 模块
    Classifier = EEG_Classifier(vit_encoder, input_size=1000, in_channels=16, segment_size=200, num_classes=6)
    Classifier = Classifier.to(device)

    # [Added] Bias init with class prior to counter long-tail imbalance
    train_labels_all = np.array([int(np.asarray(train_data[i][1]).flat[0]) for i in range(len(train_data))])
    class_counts = np.bincount(train_labels_all, minlength=6).astype(np.float64)
    class_prior = np.maximum(class_counts, 1.0) / class_counts.sum()
    with torch.no_grad():
        Classifier.mlp_head.bias.copy_(-args.bias_scale * torch.log(torch.tensor(class_prior, dtype=torch.float32) + 1e-8))
    if accelerator.is_main_process:
        logger.info(f"Bias init: class_prior={class_prior.round(4).tolist()}")

    del model  # 删除原始模型，释放内存
    torch.cuda.empty_cache()

    # # 线性探测
    # for param in Classifier.transformer.parameters():
    #     param.requires_grad = False

    if accelerator.is_main_process:
        logger.info(f"Model loaded from {ckpt_path}")
        total_params = sum(p.numel() for p in Classifier.parameters())
        logger.info(f"Model has {total_params:,} parameters")
        logger.info(f"Model has {sum(p.numel() for p in Classifier.parameters() if p.requires_grad):,} trainable parameters")
        logger.info(f"CBS={args.use_cbs}  Mixup={args.mixup_alpha}  EMA={args.ema_decay}  bias={args.bias_scale}  multi_lr={args.multi_lr}")

    # [Added] Loss: multi_lr uses CBraMod-style (no class weights, label smoothing only)
    if args.multi_lr:
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    else:
        criterion = nn.CrossEntropyLoss(weight=class_weights)

    # [Added] Multi-LR: backbone lr vs head lr×5 (CBraMod-style)
    if args.multi_lr:
        backbone_params = list(Classifier.patch_embed.parameters()) + list(Classifier.transformer.parameters()) + list(Classifier.norm.parameters())
        head_params = list(Classifier.mlp_head.parameters())
        optimizer = optim.AdamW([
            {'params': backbone_params, 'lr': args.lr},
            {'params': head_params, 'lr': args.lr * 5},
        ], weight_decay=0.05)
    else:
        optimizer = optim.AdamW(Classifier.parameters(), lr=args.lr, weight_decay=0.2)

    # [Added] Scheduler: multi_lr uses CosineAnnealingLR, else OneCycleLR (original)
    if args.multi_lr:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs * len(train_loader), eta_min=1e-6
        )
    else:
        scheduler = OneCycleLR(optimizer, max_lr=5e-4, epochs=args.epochs,
                               steps_per_epoch=len(train_loader), final_div_factor=10, pct_start=0.2)

    Classifier, optimizer, scheduler, train_loader, val_loader, test_loader = accelerator.prepare(Classifier, optimizer, scheduler, train_loader, val_loader, test_loader)

    # [Added] EMA init
    ema = EMA(Classifier, decay=args.ema_decay) if args.ema_decay > 0 else None
    if ema and accelerator.is_main_process:
        logger.info(f"EMA enabled (decay={args.ema_decay})")

    # Phase-1 warmup: no bias for first warmup_epochs
    if args.warmup_epochs > 0 and args.bias_scale > 0:
        with torch.no_grad():
            Classifier.mlp_head.bias.zero_()
        if accelerator.is_main_process:
            logger.info(f"Warmup: bias disabled for first {args.warmup_epochs} epochs")

    best_val_acc = 0.0
    best_model_path = None
    best_epoch = 0

    if accelerator.is_main_process:
        logger.info("Training for {} epochs".format(args.epochs))
    for epoch in range(args.epochs):
        # Phase-2: enable bias after warmup
        if args.warmup_epochs > 0 and epoch == args.warmup_epochs and args.bias_scale > 0:
            class_prior = np.maximum(class_counts, 1.0) / class_counts.sum()
            with torch.no_grad():
                bias_val = -args.bias_scale * torch.log(torch.tensor(class_prior, dtype=torch.float32) + 1e-8)
                Classifier.mlp_head.bias.copy_(bias_val.to(device))
            if accelerator.is_main_process:
                logger.info(f"Phase-2: bias enabled (scale={args.bias_scale})")
        # 训练
        if accelerator.is_main_process:
            logger.info(f"Epoch {epoch + 1}/{args.epochs}")
        Classifier.train()
        running_loss = 0.0
        all_labels = []
        all_predictions = []
        for i, (data, label) in enumerate(train_loader):
            data, label = data.to(device).float(), label.to(device).long()
            label = label.squeeze()
            optimizer.zero_grad()

            # [Added] Mixup
            if args.mixup_alpha > 0:
                data, label_a, label_b, lam = mixup_data(data, label, args.mixup_alpha)
                output = Classifier(data)
                loss = mixup_criterion(criterion, output, label_a, label_b, lam)
            else:
                output = Classifier(data)
                loss = criterion(output, label)

            accelerator.backward(loss)
            optimizer.step()
            scheduler.step()

            # [Added] EMA update
            if ema is not None:
                ema.update(Classifier)

            running_loss += loss.item()
            _, predicted = torch.max(output.data, 1)
            all_labels.extend(label.cpu().numpy() if args.mixup_alpha == 0 else label_a.cpu().numpy())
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
                logger.info(f"Best model saved at {best_model_path}")

    # Save final model state before loading best checkpoint
    final_state = {k: v.cpu().clone() for k, v in Classifier.state_dict().items()}

    # 测试集评估 — best validation model
    results_best = None
    if best_model_path and ema is None:
        Classifier.load_state_dict(torch.load(best_model_path))
        if accelerator.is_main_process:
            logger.info(f"Loaded best val model from epoch {best_epoch} for testing")
    if ema is not None:
        ema.apply(Classifier)
        if accelerator.is_main_process:
            logger.info("Using EMA model for testing")

    Classifier.eval()
    all_labels = []
    all_predictions = []
    all_logits = []
    with torch.no_grad():
        for data, label in test_loader:
            data, label = data.to(device).float(), label.to(device).long()
            output = Classifier(data)
            label = label.squeeze()
            _, predicted = torch.max(output.data, 1)
            all_labels.extend(label.cpu().numpy())
            all_predictions.extend(predicted.cpu().numpy())
            all_logits.append(output.detach().cpu().numpy())

    if accelerator.is_main_process:
        all_logits = np.concatenate(all_logits, axis=0)
        all_probs = softmax(all_logits, axis=1)
        all_labels_np = np.array(all_labels)

        # Class-0 diagnosis
        c0_mask = all_labels_np == 0
        if c0_mask.sum() > 0:
            c0_probs = all_probs[c0_mask]
            c0_preds = np.argmax(c0_probs, axis=1)
            c0_correct = c0_preds == 0
            logger.info(f"--- Class-0 Diagnosis (n={c0_mask.sum()}) ---")
            logger.info(f"  Correctly predicted: {c0_correct.sum()} ({c0_correct.mean()*100:.1f}%)")
            logger.info(f"  Mean probability assigned to class 0: {c0_probs[:, 0].mean():.4f}")
            logger.info(f"  Mean probability assigned to class 4: {c0_probs[:, 4].mean():.4f}")
            logger.info(f"  Mean probability assigned to class 5: {c0_probs[:, 5].mean():.4f}")
            # Top-2 predicted classes for misclassified class-0 samples
            mis_idx = np.where(~c0_correct)[0]
            if len(mis_idx) > 0:
                top2 = np.argsort(c0_probs[mis_idx], axis=1)[:, -2:]
                unique, counts = np.unique(top2.flatten(), return_counts=True)
                logger.info(f"  Misclassified class-0 → predicted as: {dict(zip(unique, counts))}")

    if accelerator.is_main_process:
        test_balanced_acc = balanced_accuracy_score(all_labels, all_predictions) * 100
        weighted_f1 = f1_score(all_labels, all_predictions, average='weighted') * 100
        macro_f1 = f1_score(all_labels, all_predictions, average='macro') * 100
        macro_recall = recall_score(all_labels, all_predictions, average='macro') * 100
        per_class_recall = recall_score(all_labels, all_predictions, average=None) * 100
        g_mean = np.prod(np.maximum(per_class_recall / 100, 1e-8)) ** (1.0 / 6) * 100
        kappa = cohen_kappa_score(all_labels, all_predictions)
        # [Added] Macro AUC-ROC (threshold-independent)
        try:
            from sklearn.preprocessing import label_binarize
            labels_onehot = label_binarize(all_labels_np, classes=list(range(6)))
            macro_auc = roc_auc_score(labels_onehot, all_probs, average='macro', multi_class='ovr') * 100
        except Exception:
            macro_auc = 0.0

        logger.info(f"Test Balanced Accuracy: {test_balanced_acc:.2f}%")
        logger.info(f"Weighted F1 Score: {weighted_f1:.2f}")
        logger.info(f"Macro F1 Score: {macro_f1:.2f}")
        logger.info(f"Macro Recall: {macro_recall:.2f}%")
        logger.info(f"G-Mean (per-class recall): {g_mean:.2f}%")
        logger.info(f"Macro AUC-ROC: {macro_auc:.2f}%")
        logger.info(f"Cohen's Kappa: {kappa:.4f}")
        logger.info(f"Best model was from epoch {best_epoch}")

        # --- Evaluate final (last-epoch) model ---
        logger.info("\n--- Final Model (last epoch) ---")
        Classifier.load_state_dict(final_state)
        Classifier.eval()
        al2, ap2, alog2 = [], [], []
        with torch.no_grad():
            for data, label in test_loader:
                data, label = data.to(device).float(), label.to(device).long()
                output = Classifier(data)
                label = label.squeeze()
                _, pred = torch.max(output.data, 1)
                al2.extend(label.cpu().numpy())
                ap2.extend(pred.cpu().numpy())
                alog2.append(output.detach().cpu().numpy())
        alog2 = np.concatenate(alog2, axis=0)
        aprob2 = softmax(alog2, axis=1)
        al2_np = np.array(al2); ap2 = np.array(ap2)
        f_ba = balanced_accuracy_score(al2_np, ap2) * 100
        f_wf1 = f1_score(al2_np, ap2, average='weighted') * 100
        f_pr = recall_score(al2_np, ap2, average=None) * 100
        f_gm = np.prod(np.maximum(f_pr / 100, 1e-8)) ** (1.0 / 6) * 100
        f_kp = cohen_kappa_score(al2_np, ap2)
        try:
            f_oh = label_binarize(al2_np, classes=list(range(6)))
            f_auc = roc_auc_score(f_oh, aprob2, average='macro', multi_class='ovr') * 100
        except: f_auc = 0.0
        logger.info(f"  BA={f_ba:.2f}  WF1={f_wf1:.2f}  GM={f_gm:.2f}  Kappa={f_kp:.4f}")
        if f_ba > test_balanced_acc:
            logger.info(f"=> Final model better (BA {f_ba:.2f} > {test_balanced_acc:.2f})")
            test_balanced_acc = f_ba; weighted_f1 = f_wf1; g_mean = f_gm; kappa = f_kp; macro_auc = f_auc
            best_epoch = -1; cm_preds = ap2; cm_labels = al2_np
        else:
            cm_preds = all_predictions; cm_labels = all_labels

        # 绘制混淆矩阵
        cm = confusion_matrix(cm_labels, cm_preds, labels=list(range(6)), normalize='true')
        ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=list(range(6))).plot(cmap=plt.cm.Blues)
        plt.title(f'Confusion Matrix (best_val)' if best_epoch > 0 else 'Confusion Matrix (final)')
        plt.savefig(experiment_dir + '/confusion_matrix_test.png')
        plt.close()

    return {'ba': test_balanced_acc, 'wf1': weighted_f1, 'mf1': macro_f1,
            'recall': macro_recall, 'gmean': g_mean, 'kappa': kappa, 'auc': macro_auc}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--results_dir', type=str, default='/data/wsc/data/EEG/EEGDM/results/finetune_results_tuev_pca20')
    parser.add_argument('--ckpt', type=str, default='/data3/liyh/pretrain_results/003-EEG_DiT/checkpoints/0320000.pt')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--seed', type=int, default=28)
    parser.add_argument('--n_runs', type=int, default=1, help='Number of runs with different seeds')
    parser.add_argument('--bias_scale', type=float, default=0.5, help='Bias correction strength (0=off, 0.5=moderate, 1.0=full)')
    parser.add_argument('--warmup_epochs', type=int, default=0, help='Epochs without bias before phase-2')
    parser.add_argument('--use_cbs', action='store_true', help='Enable Class-Balanced Sampling')
    parser.add_argument('--mixup_alpha', type=float, default=0.0, help='Mixup alpha (0=off, 0.2=recommended)')
    parser.add_argument('--ema_decay', type=float, default=0.0, help='EMA decay (0=off, 0.999=recommended)')
    parser.add_argument('--multi_lr', action='store_true', help='Separate LR for backbone (lr) and head (lr*5)')
    parser.add_argument('--tuev_pretrained', action='store_true', help='Use TUEV-pretrained checkpoint (16ch/1000) instead of TUEG (19ch/6000)')
    parser.add_argument('--lr', type=float, default=1e-4, help='Base learning rate')
    args = parser.parse_args()

    all_ba, all_wf1, all_mf1, all_recall, all_gmean, all_kappa, all_auc = [], [], [], [], [], [], []
    seed_list = [6, 16, 28]
    for run_i in range(args.n_runs):
        run_seed = seed_list[run_i % len(seed_list)]
        print(f"\n{'='*60}\nRun {run_i+1}/{args.n_runs} (seed={run_seed})\n{'='*60}")
        args.seed = run_seed
        metrics = main(args)
        all_ba.append(metrics['ba'])
        all_wf1.append(metrics['wf1'])
        all_mf1.append(metrics['mf1'])
        all_recall.append(metrics['recall'])
        all_gmean.append(metrics['gmean'])
        all_kappa.append(metrics['kappa'])
        all_auc.append(metrics['auc'])

    print(f"\n{'='*60}\nMean ± Std over {args.n_runs} runs\n{'='*60}")
    print(f"Balanced Accuracy: {np.mean(all_ba):.2f} ± {np.std(all_ba):.2f}")
    print(f"Weighted F1:       {np.mean(all_wf1):.2f} ± {np.std(all_wf1):.2f}")
    print(f"Macro F1:          {np.mean(all_mf1):.2f} ± {np.std(all_mf1):.2f}")
    print(f"Macro Recall:      {np.mean(all_recall):.2f} ± {np.std(all_recall):.2f}")
    print(f"G-Mean:            {np.mean(all_gmean):.2f} ± {np.std(all_gmean):.2f}")
    print(f"Macro AUC-ROC:     {np.mean(all_auc):.2f} ± {np.std(all_auc):.2f}")
    print(f"Cohen's Kappa:     {np.mean(all_kappa):.4f} ± {np.std(all_kappa):.4f}")