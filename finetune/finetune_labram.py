"""
LaBraM fine-tune on TUEV — matches EEGPT hyperparameters.
Only requires: timm, modeling_finetune.py from LaBraM repo.
"""
import os, sys, argparse, pickle, random, logging
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (confusion_matrix, ConfusionMatrixDisplay,
    balanced_accuracy_score, f1_score, cohen_kappa_score, recall_score, roc_auc_score)
from scipy.special import softmax
from torch.optim.lr_scheduler import OneCycleLR
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from timm.models import create_model
import LaBraM.modeling_finetune  # noqa


# ===================== logging =====================

def create_logger(log_dir):
    os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger('labram_tuev')
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fh = logging.FileHandler(os.path.join(log_dir, 'log.txt'))
    fh.setFormatter(logging.Formatter('[%(asctime)s] %(message)s', datefmt='%Y-%m-%d %H:%M:%S'))
    sh = logging.StreamHandler()
    sh.setFormatter(logging.Formatter('[%(asctime)s] %(message)s', datefmt='%Y-%m-%d %H:%M:%S'))
    logger.addHandler(fh); logger.addHandler(sh)
    return logger


# ===================== dataset =====================

class TUEV_Dataset(Dataset):
    def __init__(self, file_paths):
        self.file_paths = file_paths
    def __len__(self):
        return len(self.file_paths)
    def __getitem__(self, idx):
        with open(self.file_paths[idx], 'rb') as f:
            raw = pickle.load(f)
        sig = raw['signal'].astype(np.float32)
        lab = int(np.asarray(raw['label']).flat[0]) - 1
        scaler = StandardScaler()
        sig = scaler.fit_transform(sig.T).T.astype(np.float32)
        return sig, lab


def create_TUEV_Dataset(path):
    train_files, eval_files = [], []
    for split, lst in [('processed_train', train_files), ('processed_eval', eval_files)]:
        d = os.path.join(path, split)
        for root, _, files in os.walk(d):
            for fn in files:
                if fn.endswith('.pkl'):
                    lst.append(os.path.join(root, fn))
    return TUEV_Dataset(train_files), TUEV_Dataset(eval_files)


def collate_fn(batch):
    PATCH = 200
    xs, ys = [], []
    for sig, lab in batch:
        sig = torch.tensor(sig, dtype=torch.float32)
        n_patch = sig.shape[1] // PATCH
        sig = sig[:, :n_patch * PATCH].view(sig.shape[0], n_patch, PATCH)
        xs.append(sig); ys.append(lab)
    return torch.stack(xs, dim=0), torch.tensor(ys, dtype=torch.long)


# ===================== metrics =====================

def compute_and_print_metrics(labels, logits, logger, tag="Test"):
    probs = softmax(logits, axis=1)
    preds = np.argmax(probs, axis=1)
    labels = np.array(labels).flatten()

    c0 = labels == 0
    if c0.sum():
        c0p = probs[c0]; c0c = np.argmax(c0p, axis=1) == 0
        logger.info(f"--- Class-0 Diagnosis ({tag}, n={c0.sum()}) ---")
        logger.info(f"  Correct: {c0c.sum()} ({c0c.mean()*100:.1f}%)")
        logger.info(f"  Mean prob c0/c4/c5: {c0p[:,0].mean():.4f} / {c0p[:,4].mean():.4f} / {c0p[:,5].mean():.4f}")
        mis = np.where(~c0c)[0]
        if len(mis):
            t2 = np.argsort(c0p[mis], axis=1)[:,-2:]
            u, c = np.unique(t2.flatten(), return_counts=True)
            logger.info(f"  Misclassified as: {dict(zip(u, c))}")

    ba = balanced_accuracy_score(labels, preds) * 100
    wf1 = f1_score(labels, preds, average='weighted') * 100
    mf1 = f1_score(labels, preds, average='macro') * 100
    mr = recall_score(labels, preds, average='macro') * 100
    pr = recall_score(labels, preds, average=None) * 100
    gm = np.prod(np.maximum(pr/100, 1e-8)) ** (1./6) * 100
    kp = cohen_kappa_score(labels, preds)
    # Macro AUC-ROC
    try:
        from sklearn.preprocessing import label_binarize
        labels_onehot = label_binarize(labels, classes=list(range(6)))
        macro_auc = roc_auc_score(labels_onehot, probs, average='macro', multi_class='ovr') * 100
    except Exception:
        macro_auc = 0.0
    logger.info(f"BA={ba:.2f}  WF1={wf1:.2f}  MF1={mf1:.2f}  MRec={mr:.2f}  GM={gm:.2f}  AUC={macro_auc:.2f}  Kappa={kp:.4f}")
    return {'ba': ba, 'wf1': wf1, 'mf1': mf1, 'recall': mr, 'gmean': gm, 'kappa': kp, 'auc': macro_auc,
            'preds': preds, 'labels': labels}


# ===================== main =====================

def set_seed(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main(args, logger=None):
    device = torch.device(args.device)
    set_seed(args.seed)

    # data
    train_data, test_data = create_TUEV_Dataset(args.data_path)
    rng = np.random.RandomState(42)
    val_idx = rng.choice(len(test_data), int(len(test_data)*0.2), replace=False)
    val_data = Subset(test_data, val_idx)
    if logger:
        logger.info(f"train={len(train_data)}  val={len(val_data)}  test={len(test_data)}")

    train_loader = DataLoader(train_data, args.batch_size, shuffle=True,
                              num_workers=args.num_workers, collate_fn=collate_fn, drop_last=True)
    val_loader = DataLoader(val_data, args.batch_size, shuffle=False,
                            num_workers=args.num_workers, collate_fn=collate_fn)
    test_loader = DataLoader(test_data, args.batch_size, shuffle=False,
                             num_workers=args.num_workers, collate_fn=collate_fn)

    # model
    model = create_model(
        'labram_base_patch200_200', pretrained=False, num_classes=6,
        input_size=1000, init_values=0.1, drop_path_rate=0.1,
        drop_rate=0.0, attn_drop_rate=0.0, use_mean_pooling=True,
        init_scale=0.001, use_rel_pos_bias=True, use_abs_pos_emb=True,
        qkv_bias=False, rel_pos_bias=True, drop_block_rate=None,
    ).to(device)

    input_chans = None
    if os.path.isfile(args.ckpt):
        if logger: logger.info(f"Loading {args.ckpt}")
        ck = torch.load(args.ckpt, map_location='cpu')
        sd = ck.get('model', ck)
        new_sd = {}
        for k, v in sd.items():
            new_sd[k[len('student.'):] if k.startswith('student.') else k] = v
        for k in ['head.weight', 'head.bias']:
            if k in new_sd and new_sd[k].shape != model.state_dict()[k].shape:
                del new_sd[k]
        for k in list(new_sd.keys()):
            if 'relative_position_index' in k:
                del new_sd[k]
        msg = model.load_state_dict(new_sd, strict=False)
        if logger: logger.info(f"Loaded — missing: {len(msg.missing_keys)}  unexpected: {len(msg.unexpected_keys)}")

        n_channels = train_data[0][0].shape[0]
        old_pos = model.pos_embed.data
        cls_token = old_pos[:, :1, :]
        patch = old_pos[:, 1:, :]
        patch = patch.view(1, n_channels, -1, 200)
        patch = patch.mean(dim=2)
        new_pos = torch.cat([cls_token, patch], dim=1)
        if logger: logger.info(f"Pos_embed: {old_pos.shape} → {new_pos.shape}")
        model.pos_embed = nn.Parameter(new_pos)
    else:
        if logger: logger.warning(f"Checkpoint not found: {args.ckpt}")

    if logger:
        logger.info(f"Params: {sum(p.numel() for p in model.parameters()):,}")

    # Match EEGPT hyperparams: no class weights, no label smoothing
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = OneCycleLR(optimizer, max_lr=args.lr, epochs=args.epochs,
                           steps_per_epoch=len(train_loader), final_div_factor=10, pct_start=0.2)

    best_val_ba = -1
    best_state = None
    for epoch in range(args.epochs):
        model.train()
        train_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device).float(), y.to(device).long()
            optimizer.zero_grad()
            loss = criterion(model(x, input_chans=input_chans), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)

        # validation
        model.eval()
        val_preds, val_labels = [], []
        with torch.no_grad():
            for x, y in val_loader:
                logits = model(x.to(device).float(), input_chans=input_chans).cpu().numpy()
                val_preds.append(np.argmax(logits, axis=1))
                val_labels.append(y.numpy())
        val_ba = balanced_accuracy_score(np.concatenate(val_labels), np.concatenate(val_preds)) * 100
        if logger:
            logger.info(f"Epoch {epoch+1:3d}/{args.epochs}  Train Loss={train_loss:.4f}  Val BA={val_ba:.2f}")
        if val_ba > best_val_ba:
            best_val_ba = val_ba
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    # test
    if best_state:
        model.load_state_dict(best_state)
    model.eval()
    all_logits, all_labels = [], []
    with torch.no_grad():
        for x, y in test_loader:
            all_logits.append(model(x.to(device).float(), input_chans=input_chans).cpu().numpy())
            all_labels.append(y.numpy())
    all_logits = np.concatenate(all_logits)
    all_labels = np.concatenate(all_labels)

    metrics = compute_and_print_metrics(all_labels, all_logits, logger)

    # confusion matrix
    cm = confusion_matrix(all_labels, metrics['preds'], labels=list(range(6)), normalize='true')
    ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=list(range(6))).plot(cmap=plt.cm.Blues)
    plt.title('LaBraM TUEV')
    os.makedirs(args.output_dir, exist_ok=True)
    plt.savefig(os.path.join(args.output_dir, 'cm.png'), dpi=150)
    plt.close()

    return metrics


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', default='./checkpoints/LaBraM/labram-base.pth')
    p.add_argument('--data_path', default='/data3/liyh/TUEV_refine')
    p.add_argument('--output_dir', default='./results/labram_tuev')
    p.add_argument('--device', default='cuda')
    p.add_argument('--epochs', type=int, default=40)
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--lr', type=float, default=4e-4)
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--seed', type=int, default=27)
    p.add_argument('--n_runs', type=int, default=3)
    args = p.parse_args()

    logger = create_logger(args.output_dir)
    logger.info(f"LaBraM TUEV finetune | epochs={args.epochs} lr={args.lr} wd=0.01 | {'pretrained' if os.path.isfile(args.ckpt) else 'scratch'}")

    all_ba, all_wf1, all_mf1, all_recall, all_gmean, all_kappa = [], [], [], [], [], []
    for run_i in range(args.n_runs):
        args.seed = args.seed + run_i
        logger.info(f"{'='*50}\nRun {run_i+1}/{args.n_runs}  seed={args.seed}\n{'='*50}")
        m = main(args, logger=logger)
        all_ba.append(m['ba']); all_wf1.append(m['wf1']); all_mf1.append(m['mf1'])
        all_recall.append(m['recall']); all_gmean.append(m['gmean']); all_kappa.append(m['kappa'])

    logger.info(f"\n{'='*50}\nMean ± Std ({args.n_runs} runs)\n{'='*50}")
    for name, vals in [('BA',all_ba),('WF1',all_wf1),('MF1',all_mf1),
                        ('MRec',all_recall),('GM',all_gmean),('Kappa',all_kappa)]:
        logger.info(f"{name}: {np.mean(vals):.2f} ± {np.std(vals):.2f}")
