import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split, WeightedRandomSampler, ConcatDataset
import argparse
import logging
from glob import glob
import random
import pickle
from accelerate import Accelerator
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, balanced_accuracy_score, f1_score, cohen_kappa_score, classification_report
import matplotlib.pyplot as plt
from torch.optim.lr_scheduler import OneCycleLR

import sys

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.abspath(os.path.join(THIS_DIR, ".."))
sys.path.insert(0, PARENT_DIR)

from EEG_Encoder_ViT import EEG_ViT_models
from Dataset import create_TUEV_Dataset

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
    omega = 1. / 10000**omega

    pos = pos.reshape(-1)
    out = np.einsum('m,d->md', pos, omega)

    emb_sin = np.sin(out)
    emb_cos = np.cos(out)

    emb = np.concatenate([emb_sin, emb_cos], axis=1)
    return emb


class PatchEmbedding(nn.Module):
    def __init__(self, vit_encoder, in_channels, patch_size, emb_size, signal_length):
        super(PatchEmbedding, self).__init__()
        self.patch_size = patch_size
        self.signal_length = signal_length
        self.emb_size = emb_size
        self.proj = vit_encoder.patch_embed.proj
        self.pos_embed = nn.Parameter(torch.randn(in_channels * (signal_length // patch_size), emb_size))

    def initialize_pos_embed(self):
        pos_embed = get_1d_sincos_pos_embed(self.pos_embed.shape[-1], np.arange(self.pos_embed.shape[0]))
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float())

    def forward(self, x):
        tokens = []
        for i in range(x.shape[1]):
            channel_tokens = self.proj(x[:, i:i + 1, :]).flatten(2).transpose(1, 2)
            tokens.append(channel_tokens)
        x = torch.cat(tokens, dim=1)
        x = x + self.pos_embed
        return x


class EEG_Classifier(nn.Module):
    def __init__(self, input_size, in_channels, segment_size, num_classes, encoder_type='EEG_ViT_large'):
        super(EEG_Classifier, self).__init__()

        encoder = EEG_ViT_models[encoder_type](
            in_channels=in_channels,
            patch_size=segment_size,
            signal_length=input_size,
        )

        self.patch_embed = PatchEmbedding(encoder, in_channels, segment_size, 512, input_size)
        self.transformer = encoder.transformer
        self.norm = encoder.norm
        self.mlp_head = nn.Linear(512, num_classes)
        self.patch_embed.initialize_pos_embed()

    def forward(self, x):
        x = self.patch_embed(x)
        if isinstance(self.transformer, nn.Sequential):
            x = self.transformer(x)
        else:
            x = self.transformer(x).last_hidden_state
        x = self.norm(x)
        x = x.mean(dim=1)
        x = self.mlp_head(x)
        return x


def compute_class_weights(dataset, num_classes):
    """
    Compute inverse-frequency class weights from a dataset or subset.
    """
    labels = []
    for _, label in dataset:
        if hasattr(label, "item"):
            labels.append(int(label.item()))
        else:
            labels.append(int(label))

    class_counts = np.bincount(labels, minlength=num_classes)
    class_counts = np.maximum(class_counts, 1)
    class_weights = 1.0 / class_counts
    class_weights = class_weights / class_weights.sum() * len(class_counts)
    return torch.tensor(class_weights, dtype=torch.float32)


def compute_class_counts(dataset, num_classes):
    labels = extract_labels(dataset)
    class_counts = np.bincount(labels, minlength=num_classes)
    class_counts = np.maximum(class_counts, 1)
    return class_counts


def build_class_weights_from_counts(class_counts, mode='inverse_sqrt'):
    class_counts = np.maximum(np.asarray(class_counts, dtype=np.float64), 1.0)
    if mode == 'inverse':
        class_weights = 1.0 / class_counts
    elif mode == 'inverse_sqrt':
        class_weights = 1.0 / np.sqrt(class_counts)
    elif mode == 'uniform':
        class_weights = np.ones_like(class_counts, dtype=np.float64)
    else:
        raise ValueError(f"Unsupported class weight mode: {mode}")
    class_weights = class_weights / class_weights.sum() * len(class_weights)
    return torch.tensor(class_weights, dtype=torch.float32)


def extract_labels(dataset):
    labels = []
    for _, label in dataset:
        if hasattr(label, "item"):
            labels.append(int(label.item()))
        else:
            labels.append(int(label))
    return np.array(labels, dtype=np.int64)


def build_weighted_sampler(dataset, num_classes, mode='inverse_sqrt'):
    labels = extract_labels(dataset)
    class_counts = np.bincount(labels, minlength=num_classes)
    class_counts = np.maximum(class_counts, 1)
    if mode == 'inverse':
        class_sample_weights = 1.0 / class_counts
    elif mode == 'inverse_sqrt':
        class_sample_weights = 1.0 / np.sqrt(class_counts)
    elif mode == 'uniform':
        class_sample_weights = np.ones_like(class_counts, dtype=np.float64)
    else:
        raise ValueError(f"Unsupported sampler mode: {mode}")
    sample_weights = class_sample_weights[labels]
    sample_weights = torch.tensor(sample_weights, dtype=torch.double)
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)
    return sampler, class_counts, class_sample_weights


class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits, targets):
        log_probs = nn.functional.log_softmax(logits, dim=1)
        probs = torch.exp(log_probs)
        targets = targets.long()
        log_pt = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        focal_factor = (1 - pt) ** self.gamma

        if self.alpha is not None:
            alpha_t = self.alpha.gather(0, targets)
            focal_loss = -alpha_t * focal_factor * log_pt
        else:
            focal_loss = -focal_factor * log_pt

        if self.reduction == 'mean':
            return focal_loss.mean()
        if self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss


class BalancedSoftmaxLoss(nn.Module):
    def __init__(self, class_counts, label_smoothing=0.0):
        super().__init__()
        class_counts = np.maximum(np.asarray(class_counts, dtype=np.float64), 1.0)
        self.register_buffer("log_prior", torch.log(torch.tensor(class_counts, dtype=torch.float32)))
        self.label_smoothing = label_smoothing

    def forward(self, logits, targets):
        adjusted_logits = logits + self.log_prior.unsqueeze(0).to(logits.device)
        return nn.functional.cross_entropy(
            adjusted_logits,
            targets,
            label_smoothing=self.label_smoothing,
        )


def build_train_val_split(train_dataset, val_ratio, seed):
    """
    Split only the official training set into train/val to avoid using eval/test
    samples for model selection.
    """
    train_len = len(train_dataset)
    val_len = max(1, int(train_len * val_ratio))
    train_len = train_len - val_len
    generator = torch.Generator().manual_seed(seed)
    return random_split(train_dataset, [train_len, val_len], generator=generator)


def load_synthetic_tuev_data(synthetic_dir):
    """
    Load synthetic TUEV .pkl files and return a Dataset compatible with TUEV_Dataset.
    Matches TUEV_Dataset behavior: applies per-sample StandardScaler, returns numpy arrays.
    """
    if not synthetic_dir or not os.path.isdir(synthetic_dir):
        return None, 0

    pkl_files = sorted(glob(os.path.join(synthetic_dir, "*.pkl")))
    if not pkl_files:
        return None, 0

    samples = []
    for p in pkl_files:
        with open(p, "rb") as f:
            obj = pickle.load(f)
        sig = np.asarray(obj["signal"], dtype=np.float32)
        lab = int(obj["label"])
        lab = lab - 1  # TUEV labels 1-6 -> 0-5
        if sig.shape != (16, 1000):
            continue
        # Apply same per-sample StandardScaler normalization as TUEV_Dataset
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        sig = scaler.fit_transform(sig.T).T.astype(np.float32)
        samples.append((sig, lab))

    if not samples:
        return None, 0

    class SyntheticTUEV_Dataset(torch.utils.data.Dataset):
        def __init__(self, samples):
            self.samples = samples
        def __len__(self):
            return len(self.samples)
        def __getitem__(self, idx):
            sig, lab = self.samples[idx]
            return sig.copy(), np.int64(lab)

    return SyntheticTUEV_Dataset(samples), len(samples)


def evaluate_model(model, loader, device, accelerator):
    model.eval()
    all_labels = []
    all_predictions = []

    with torch.no_grad():
        for data, label in loader:
            data = data.to(device).float()
            label = label.to(device).long().view(-1)
            output = model(data)
            predicted = torch.argmax(output, dim=1)

            gathered_pred, gathered_label = accelerator.gather_for_metrics((predicted, label))
            all_labels.extend(gathered_label.cpu().numpy())
            all_predictions.extend(gathered_pred.cpu().numpy())

    return all_labels, all_predictions


def compute_metrics(labels, predictions):
    return {
        "balanced_acc": balanced_accuracy_score(labels, predictions) * 100,
        "macro_f1": f1_score(labels, predictions, average='macro') * 100,
        "weighted_f1": f1_score(labels, predictions, average='weighted') * 100,
        "kappa": cohen_kappa_score(labels, predictions),
    }


def get_selection_metric(metrics, metric_name):
    metric_map = {
        "balanced_acc": metrics["balanced_acc"],
        "macro_f1": metrics["macro_f1"],
        "weighted_f1": metrics["weighted_f1"],
        "kappa": metrics["kappa"],
    }
    return metric_map[metric_name]


def collate_fn(batch):
    """Custom collate: squeeze labels to ensure consistent tensor shape."""
    data = torch.stack([torch.as_tensor(b[0]) for b in batch], dim=0)
    labels = torch.tensor([np.asarray(b[1]).item() for b in batch], dtype=torch.long)
    return data, labels


def main(args):
    accelerator = Accelerator()
    device = accelerator.device
    print(f"Device: {device}")

    set_seed(args.seed)

    tuev_path = args.data_path
    train_dataset_full, test_dataset = create_TUEV_Dataset(tuev_path)

    # Merge synthetic data into training set
    synthetic_dataset, n_synthetic = load_synthetic_tuev_data(args.synthetic_data_path)
    if synthetic_dataset is not None:
        train_dataset_full = ConcatDataset([train_dataset_full, synthetic_dataset])
        print(f'Loaded {n_synthetic} synthetic samples, merged into training set.')
    else:
        print('No synthetic data loaded.')

    train_dataset, val_dataset = build_train_val_split(train_dataset_full, args.val_ratio, args.seed)

    print('train_size:', len(train_dataset), 'val_size:', len(val_dataset), 'test_size:', len(test_dataset))

    train_sampler, train_class_counts, sampler_class_weights = build_weighted_sampler(
        train_dataset, args.num_classes, mode=args.sampler_mode
    )
    if args.use_weighted_sampler:
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, sampler=train_sampler, num_workers=args.num_workers, collate_fn=collate_fn)
    else:
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=collate_fn)

    train_class_counts_np = compute_class_counts(train_dataset, args.num_classes)
    class_weights = build_class_weights_from_counts(train_class_counts_np, mode=args.class_weight_mode).to(device)

    if accelerator.is_main_process:
        os.makedirs(args.results_dir, exist_ok=True)
        experiment_index = len(glob(f"{args.results_dir}/*"))
        model_string_name = 'EEG_ViT_TUEV_Scratch'
        experiment_dir = f"{args.results_dir}/{experiment_index:03d}-{model_string_name}"
        checkpoint_dir = f"{experiment_dir}/checkpoints"
        os.makedirs(checkpoint_dir, exist_ok=True)
        logger = create_logger(experiment_dir)
        logger.info(f"Experiment directory created at {experiment_dir}")
        logger.info(f"Data path: {tuev_path}")
        logger.info(f"Synthetic data: {n_synthetic} samples loaded from {args.synthetic_data_path}" if n_synthetic > 0 else "Synthetic data: none")
        logger.info(f"Split: train={len(train_dataset)}, val={len(val_dataset)}, test={len(test_dataset)}")
        logger.info(f"Train class counts: {train_class_counts.tolist()}")
        logger.info(f"Class weights: {class_weights.cpu().numpy().round(4).tolist()}")
        logger.info(f"Class weight mode: {args.class_weight_mode}")
        logger.info(f"Use weighted sampler: {args.use_weighted_sampler}")
        logger.info(f"Sampler mode: {args.sampler_mode}")
        logger.info(f"Sampler class weights: {np.round(sampler_class_weights, 6).tolist()}")
        logger.info(f"Use focal loss: {args.use_focal_loss}")
        logger.info(f"Loss type: {args.loss_type}")
        logger.info(f"Label smoothing: {args.label_smoothing}")
        logger.info(f"Late reweight start epoch: {args.late_reweight_start_epoch}")
        logger.info(f"Selection metric: {args.selection_metric}")
        if args.loss_type == 'balanced_softmax':
            logger.info("Loss: BalancedSoftmaxLoss")
        elif args.use_focal_loss:
            logger.info(f"Loss: FocalLoss(gamma={args.focal_gamma})")
        else:
            logger.info("Loss: CrossEntropyLoss(weight=class_weights)")

    model = EEG_Classifier(
        input_size=args.input_size,
        in_channels=args.in_channels,
        segment_size=args.segment_size,
        num_classes=args.num_classes,
        encoder_type=args.encoder_type,
    ).to(device)

    if accelerator.is_main_process:
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logger.info(f"Scratch model initialized with encoder={args.encoder_type}")
        logger.info(f"Model has {total_params:,} parameters")
        logger.info(f"Model has {trainable_params:,} trainable parameters")

    if args.loss_type == 'balanced_softmax':
        criterion = BalancedSoftmaxLoss(train_class_counts_np, label_smoothing=args.label_smoothing)
    elif args.use_focal_loss:
        criterion = FocalLoss(alpha=class_weights, gamma=args.focal_gamma)
    else:
        criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.label_smoothing)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.999))
    scheduler = OneCycleLR(
        optimizer,
        max_lr=args.max_lr,
        epochs=args.epochs,
        steps_per_epoch=len(train_loader),
        final_div_factor=10,
        pct_start=0.2,
    )

    model, optimizer, scheduler, train_loader, val_loader, test_loader = accelerator.prepare(
        model, optimizer, scheduler, train_loader, val_loader, test_loader
    )

    best_val_score = float("-inf")
    best_model_path = None
    best_epoch = 0

    if accelerator.is_main_process:
        logger.info("Training for {} epochs".format(args.epochs))

    for epoch in range(args.epochs):
        if accelerator.is_main_process:
            logger.info(f"Epoch {epoch + 1}/{args.epochs}")

        if args.loss_type == 'ce' and (not args.use_focal_loss) and args.late_reweight_start_epoch >= 0:
            if epoch < args.late_reweight_start_epoch:
                criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
            else:
                criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.label_smoothing)

        model.train()
        running_loss = 0.0
        all_labels = []
        all_predictions = []

        for data, label in train_loader:
            data = data.to(device).float()
            label = label.to(device).long().view(-1)

            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, label)

            accelerator.backward(loss)
            optimizer.step()
            scheduler.step()

            running_loss += loss.item()
            predicted = torch.argmax(output.detach(), dim=1)
            gathered_pred, gathered_label = accelerator.gather_for_metrics((predicted, label))
            all_labels.extend(gathered_label.cpu().numpy())
            all_predictions.extend(gathered_pred.cpu().numpy())

        avg_loss = running_loss / len(train_loader)
        train_metrics = compute_metrics(all_labels, all_predictions)

        if accelerator.is_main_process:
            logger.info(
                "Train Loss: {:.4f}, BA: {:.2f}%, Macro F1: {:.2f}%, Weighted F1: {:.2f}%, Kappa: {:.4f}".format(
                    avg_loss,
                    train_metrics["balanced_acc"],
                    train_metrics["macro_f1"],
                    train_metrics["weighted_f1"],
                    train_metrics["kappa"],
                )
            )

        val_labels, val_predictions = evaluate_model(model, val_loader, device, accelerator)
        val_metrics = compute_metrics(val_labels, val_predictions)

        if accelerator.is_main_process:
            logger.info(
                "Validation BA: {:.2f}%, Macro F1: {:.2f}%, Weighted F1: {:.2f}%, Kappa: {:.4f}".format(
                    val_metrics["balanced_acc"],
                    val_metrics["macro_f1"],
                    val_metrics["weighted_f1"],
                    val_metrics["kappa"],
                )
            )

            current_score = get_selection_metric(val_metrics, args.selection_metric)
            if current_score > best_val_score:
                best_val_score = current_score
                best_model_path = checkpoint_dir + '/best_model.pth'
                best_epoch = epoch + 1
                unwrapped_model = accelerator.unwrap_model(model)
                torch.save(unwrapped_model.state_dict(), best_model_path)
                logger.info(f"Best model saved at {best_model_path} ({args.selection_metric}={current_score:.4f})")

    accelerator.wait_for_everyone()

    if best_model_path is not None:
        unwrapped_model = accelerator.unwrap_model(model)
        state_dict = torch.load(best_model_path, map_location='cpu', weights_only=False)
        unwrapped_model.load_state_dict(state_dict)

    test_labels, test_predictions = evaluate_model(model, test_loader, device, accelerator)

    if accelerator.is_main_process:
        test_metrics = compute_metrics(test_labels, test_predictions)

        logger.info(f"Test Accuracy: {test_metrics['balanced_acc']:.2f}%")
        logger.info(f"Macro F1 Score: {test_metrics['macro_f1']:.2f}")
        logger.info(f"Weighted F1 Score: {test_metrics['weighted_f1']:.2f}")
        logger.info(f"Cohen's Kappa: {test_metrics['kappa']:.4f}")
        logger.info(f"Best model was from epoch {best_epoch}")
        report = classification_report(
            test_labels,
            test_predictions,
            labels=list(range(args.num_classes)),
            digits=4,
            zero_division=0,
        )
        logger.info("Classification Report:\n" + report)

        cm = confusion_matrix(test_labels, test_predictions, normalize='true')
        disp = ConfusionMatrixDisplay(confusion_matrix=cm)
        disp.plot(cmap=plt.cm.Blues)
        plt.title('Confusion Matrix on Test Set')
        plt.savefig(experiment_dir + '/confusion_matrix_test.png')
        plt.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', type=str, default='/data3/liyh/TUEV_refine')
    parser.add_argument('--synthetic_data_path', type=str, default='./data/generated_tuev',
                        help='Path to synthetic TUEV .pkl files (leave empty to skip).')
    parser.add_argument('--results_dir', type=str, default='./results/from_scratch')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--val_ratio', type=float, default=0.1)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--max_lr', type=float, default=5e-4)
    parser.add_argument('--weight_decay', type=float, default=0.2)
    parser.add_argument('--input_size', type=int, default=1000)
    parser.add_argument('--in_channels', type=int, default=16)
    parser.add_argument('--segment_size', type=int, default=200)
    parser.add_argument('--num_classes', type=int, default=6)
    parser.add_argument('--encoder_type', type=str, default='EEG_ViT_large')
    parser.add_argument('--loss_type', type=str, default='ce', choices=['ce', 'balanced_softmax'])
    parser.add_argument('--class_weight_mode', type=str, default='inverse_sqrt', choices=['inverse', 'inverse_sqrt', 'uniform'])
    parser.add_argument('--label_smoothing', type=float, default=0.05)
    parser.add_argument('--late_reweight_start_epoch', type=int, default=-1)
    parser.add_argument('--focal_gamma', type=float, default=2.0)
    parser.add_argument('--use_weighted_sampler', action='store_true')
    parser.add_argument('--use_focal_loss', action='store_true')
    parser.add_argument('--selection_metric', type=str, default='macro_f1', choices=['balanced_acc', 'macro_f1', 'weighted_f1', 'kappa'])
    parser.add_argument('--sampler_mode', type=str, default='inverse_sqrt', choices=['inverse', 'inverse_sqrt', 'uniform'])
    args = parser.parse_args()
    main(args)
