# --------------------------------------------------------
# Large Brain Model for Learning Generic Representations with Tremendous EEG Data in BCI
# Fine-tuning script for DMER dataset with distribution prediction
# --------------------------------------------------------

import argparse
import datetime
import numpy as np
import time
import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
import json
import os
from pathlib import Path
from collections import OrderedDict
from sklearn.model_selection import StratifiedKFold, train_test_split
from timm.data.mixup import Mixup
from timm.models import create_model
from timm.utils import ModelEma
from optim_factory import create_optimizer, get_parameter_groups, LayerDecayValueAssigner

from engine_for_finetuning import train_one_epoch, evaluate
from utils import NativeScalerWithGradNormCount as NativeScaler
import utils
from scipy import interpolate
import modeling_finetune
import pickle
import pandas as pd
from scipy import spatial
from einops import rearrange


class KLDivLoss(nn.Module):
    """KL散度损失函数，用于分布预测"""
    def __init__(self, reduction='mean'):
        super().__init__()
        self.reduction = reduction
        self.kl_div = nn.KLDivLoss(reduction='none')
    
    def forward(self, pred_logits, target_dist):
        """
        Args:
            pred_logits: (B, num_classes) 模型输出的logits
            target_dist: (B, num_classes) 真实的分布（已归一化）
        """
        # 将logits转换为log概率
        pred_log_prob = nn.functional.log_softmax(pred_logits, dim=1)
        
        # 计算KL散度
        kl = self.kl_div(pred_log_prob, target_dist)
        kl = kl.sum(dim=1)  # 对类别维度求和
        
        if self.reduction == 'mean':
            return kl.mean()
        elif self.reduction == 'sum':
            return kl.sum()
        else:
            return kl


def get_args():
    parser = argparse.ArgumentParser('LaBraM fine-tuning script for DMER dataset', add_help=False)
    parser.add_argument('--batch_size', default=32, type=int)
    parser.add_argument('--epochs', default=50, type=int)
    parser.add_argument('--update_freq', default=1, type=int)
    parser.add_argument('--save_ckpt_freq', default=5, type=int)

    # Model parameters
    parser.add_argument('--model', default='labram_base_patch200_200', type=str, metavar='MODEL',
                        help='Name of model to train')
    parser.add_argument('--qkv_bias', action='store_true')
    parser.add_argument('--disable_qkv_bias', action='store_false', dest='qkv_bias')
    parser.set_defaults(qkv_bias=True)
    parser.add_argument('--rel_pos_bias', action='store_true')
    parser.add_argument('--disable_rel_pos_bias', action='store_false', dest='rel_pos_bias')
    parser.set_defaults(rel_pos_bias=True)
    parser.add_argument('--abs_pos_emb', action='store_true')
    parser.set_defaults(abs_pos_emb=True)  # DMER需要绝对位置编码
    parser.add_argument('--layer_scale_init_value', default=0.1, type=float, 
                        help="0.1 for base, 1e-5 for large. set 0 to disable layer scale")

    parser.add_argument('--input_size', default=800, type=int,
                        help='EEG input size (800 for DMER: 4 seconds @ 200Hz after resampling)')

    parser.add_argument('--drop', type=float, default=0.0, metavar='PCT',
                        help='Dropout rate (default: 0.)')
    parser.add_argument('--attn_drop_rate', type=float, default=0.0, metavar='PCT',
                        help='Attention dropout rate (default: 0.)')
    parser.add_argument('--drop_path', type=float, default=0.1, metavar='PCT',
                        help='Drop path rate (default: 0.1)')

    parser.add_argument('--disable_eval_during_finetuning', action='store_true', default=False)

    parser.add_argument('--model_ema', action='store_true', default=False)
    parser.add_argument('--model_ema_decay', type=float, default=0.9999, help='')
    parser.add_argument('--model_ema_force_cpu', action='store_true', default=False, help='')

    # Optimizer parameters
    parser.add_argument('--opt', default='adamw', type=str, metavar='OPTIMIZER',
                        help='Optimizer (default: "adamw"')
    parser.add_argument('--opt_eps', default=1e-8, type=float, metavar='EPSILON',
                        help='Optimizer Epsilon (default: 1e-8)')
    parser.add_argument('--opt_betas', default=None, type=float, nargs='+', metavar='BETA',
                        help='Optimizer Betas (default: None, use opt default)')
    parser.add_argument('--clip_grad', type=float, default=None, metavar='NORM',
                        help='Clip gradient norm (default: None, no clipping)')
    parser.add_argument('--momentum', type=float, default=0.9, metavar='M',
                        help='SGD momentum (default: 0.9)')
    parser.add_argument('--weight_decay', type=float, default=0.05,
                        help='weight decay (default: 0.05)')
    parser.add_argument('--weight_decay_end', type=float, default=None, help="""Final value of the
        weight decay. We use a cosine schedule for WD and using a larger decay by
        the end of training improves performance for ViTs.""")

    parser.add_argument('--lr', type=float, default=5e-4, metavar='LR',
                        help='learning rate (default: 5e-4)')
    parser.add_argument('--layer_decay', type=float, default=0.9)

    parser.add_argument('--warmup_lr', type=float, default=1e-6, metavar='LR',
                        help='warmup learning rate (default: 1e-6)')
    parser.add_argument('--min_lr', type=float, default=1e-6, metavar='LR',
                        help='lower lr bound for cyclic schedulers that hit 0 (1e-5)')

    parser.add_argument('--warmup_epochs', type=int, default=5, metavar='N',
                        help='epochs to warmup LR, if scheduler supports')
    parser.add_argument('--warmup_steps', type=int, default=-1, metavar='N',
                        help='num of steps to warmup LR, will overload warmup_epochs if set > 0')

    # * Random Erase params
    parser.add_argument('--reprob', type=float, default=0.25, metavar='PCT',
                        help='Random erase prob (default: 0.25)')
    parser.add_argument('--remode', type=str, default='pixel',
                        help='Random erase mode (default: "pixel")')
    parser.add_argument('--recount', type=int, default=1,
                        help='Random erase count (default: 1)')
    parser.add_argument('--resplit', action='store_true', default=False,
                        help='Do not random erase first (clean) augmentation split')

    # * Finetuning params
    parser.add_argument('--finetune', default='',
                        help='finetune from checkpoint')
    parser.add_argument('--model_key', default='model|module', type=str)
    parser.add_argument('--model_prefix', default='', type=str)
    parser.add_argument('--model_filter_name', default='gzp', type=str)
    parser.add_argument('--init_scale', default=0.001, type=float)
    parser.add_argument('--use_mean_pooling', action='store_true')
    parser.set_defaults(use_mean_pooling=True)
    parser.add_argument('--use_cls', action='store_false', dest='use_mean_pooling')
    parser.add_argument('--disable_weight_decay_on_rel_pos_bias', action='store_true', default=False)

    # Dataset parameters
    parser.add_argument('--nb_classes', default=10, type=int,
                        help='number of distribution classes (10 for DMER)')
    parser.add_argument('--dataset_path', default='/data3/liutong/data/DMER', type=str,
                        help='path to DMER dataset')
    parser.add_argument('--n_folds', default=10, type=int,
                        help='number of folds for cross validation (not used in subject-level split)')

    parser.add_argument('--output_dir', default='',
                        help='path where to save, empty for no saving')
    parser.add_argument('--log_dir', default=None,
                        help='path where to tensorboard log')
    parser.add_argument('--device', default='cuda',
                        help='device to use for training / testing')
    parser.add_argument('--seed', default=None, type=int,
                        help='Random seed. If None, will run with seeds [0, 1, 2]')
    parser.add_argument('--resume', default='',
                        help='resume from checkpoint')
    parser.add_argument('--auto_resume', action='store_true')
    parser.add_argument('--no_auto_resume', action='store_false', dest='auto_resume')
    parser.set_defaults(auto_resume=True)

    parser.add_argument('--save_ckpt', action='store_true')
    parser.add_argument('--no_save_ckpt', action='store_false', dest='save_ckpt')
    parser.set_defaults(save_ckpt=False)

    parser.add_argument('--start_epoch', default=0, type=int, metavar='N',
                        help='start epoch')
    parser.add_argument('--eval', action='store_true',
                        help='Perform evaluation only')
    parser.add_argument('--dist_eval', action='store_true', default=False,
                        help='Enabling distributed evaluation')
    parser.add_argument('--num_workers', default=10, type=int)
    parser.add_argument('--pin_mem', action='store_true',
                        help='Pin CPU memory in DataLoader for more efficient (sometimes) transfer to GPU.')
    parser.add_argument('--no_pin_mem', action='store_false', dest='pin_mem')
    parser.set_defaults(pin_mem=True)

    # distributed training parameters
    parser.add_argument('--world_size', default=1, type=int,
                        help='number of distributed processes')
    parser.add_argument('--local_rank', default=-1, type=int)
    parser.add_argument('--dist_on_itp', action='store_true')
    parser.add_argument('--dist_url', default='env://',
                        help='url used to set up distributed training')

    parser.add_argument('--enable_deepspeed', action='store_true', default=False)

    return parser.parse_args()


def get_model(args):
    model = create_model(
        args.model,
        pretrained=False,
        num_classes=args.nb_classes,
        drop_rate=args.drop,
        drop_path_rate=args.drop_path,
        attn_drop_rate=args.attn_drop_rate,
        drop_block_rate=None,
        use_mean_pooling=args.use_mean_pooling,
        init_scale=args.init_scale,
        use_rel_pos_bias=args.rel_pos_bias,
        use_abs_pos_emb=args.abs_pos_emb,
        init_values=args.layer_scale_init_value,
        qkv_bias=args.qkv_bias,
    )
    return model


def load_pretrained_model(model, checkpoint_path, args):
    """Load pretrained model weights"""
    if checkpoint_path.startswith('https'):
        checkpoint = torch.hub.load_state_dict_from_url(
            checkpoint_path, map_location='cpu', check_hash=True)
    else:
        checkpoint = torch.load(checkpoint_path, map_location='cpu')

    print("Load ckpt from %s" % checkpoint_path)
    checkpoint_model = None
    for model_key in args.model_key.split('|'):
        if model_key in checkpoint:
            checkpoint_model = checkpoint[model_key]
            print("Load state_dict by model_key = %s" % model_key)
            break
    if checkpoint_model is None:
        checkpoint_model = checkpoint
    if (checkpoint_model is not None) and (args.model_filter_name != ''):
        all_keys = list(checkpoint_model.keys())
        new_dict = OrderedDict()
        for key in all_keys:
            if key.startswith('student.'):
                new_dict[key[8:]] = checkpoint_model[key]
            else:
                pass
        checkpoint_model = new_dict

    state_dict = model.state_dict()
    for k in ['head.weight', 'head.bias']:
        if k in checkpoint_model and checkpoint_model[k].shape != state_dict[k].shape:
            print(f"Removing key {k} from pretrained checkpoint")
            del checkpoint_model[k]

    all_keys = list(checkpoint_model.keys())
    for key in all_keys:
        if "relative_position_index" in key:
            checkpoint_model.pop(key)

    utils.load_state_dict(model, checkpoint_model, prefix=args.model_prefix)
    return model


def train_fold(args, train_dataset, val_dataset, test_dataset, fold_idx):
    """Train one fold of cross validation"""
    device = torch.device(args.device)
    
    # Create data loaders
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=args.pin_mem,
        drop_last=True,
    )
    
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=int(1.5 * args.batch_size),
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        drop_last=False
    )
    
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=int(1.5 * args.batch_size),
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        drop_last=False
    )
    
    # Create model
    model = get_model(args)
    patch_size = model.patch_size
    args.window_size = (1, args.input_size // patch_size)
    args.patch_size = patch_size
    
    # Load pretrained weights
    if args.finetune:
        model = load_pretrained_model(model, args.finetune, args)
    
    model.to(device)
    
    # Setup optimizer
    num_layers = model.get_num_layers()
    if args.layer_decay < 1.0:
        assigner = LayerDecayValueAssigner(list(args.layer_decay ** (num_layers + 1 - i) for i in range(num_layers + 2)))
    else:
        assigner = None
    
    skip_weight_decay_list = model.no_weight_decay()
    if args.disable_weight_decay_on_rel_pos_bias:
        for i in range(num_layers):
            skip_weight_decay_list.add("blocks.%d.attn.relative_position_bias_table" % i)
    
    optimizer = create_optimizer(
        args, model, skip_list=skip_weight_decay_list,
        get_num_layer=assigner.get_layer_id if assigner is not None else None, 
        get_layer_scale=assigner.get_scale if assigner is not None else None)
    loss_scaler = NativeScaler()
    
    # Setup learning rate schedule
    num_training_steps_per_epoch = len(train_dataset) // args.batch_size
    lr_schedule_values = utils.cosine_scheduler(
        args.lr, args.min_lr, args.epochs, num_training_steps_per_epoch,
        warmup_epochs=args.warmup_epochs, warmup_steps=args.warmup_steps,
    )
    if args.weight_decay_end is None:
        args.weight_decay_end = args.weight_decay
    wd_schedule_values = utils.cosine_scheduler(
        args.weight_decay, args.weight_decay_end, args.epochs, num_training_steps_per_epoch)
    
    # Setup loss function (KL divergence for distribution prediction)
    criterion = KLDivLoss(reduction='mean')
    
    # DMER has 18 channels, need to map to standard 1020 positions
    # Assuming standard 18-channel setup, we'll use common channel names
    # You may need to adjust these based on actual DMER channel configuration
    # Common 18-channel montage: FP1, FP2, F3, F4, C3, C4, P3, P4, O1, O2, F7, F8, T3, T4, T5, T6, FZ, CZ
    ch_names = ['FP1', 'FP2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4', 'O1', 'O2', 
                'F7', 'F8', 'T3', 'T4', 'T5', 'T6', 'FZ', 'CZ']  # 18 channels
    try:
        input_chans = utils.get_input_chans(ch_names)
    except ValueError as e:
        print(f"Warning: Some channel names not found in standard_1020. Using default mapping.")
        print(f"Error: {e}")
        # If channel names don't match, use sequential indices
        input_chans = list(range(19))  # 0 for cls token + 18 channels
    
    # Training loop
    print(f"\n=== Training Model ===")
    best_val_loss = float('inf')
    best_test_metrics = None
    
    from utils import MetricLogger, SmoothedValue
    import math
    
    for epoch in range(args.epochs):
        # Training
        model.train(True)
        metric_logger = MetricLogger(delimiter="  ")
        metric_logger.add_meter('lr', SmoothedValue(window_size=1, fmt='{value:.6f}'))
        header = f'Epoch: [{epoch}]'
        print_freq = 10
        optimizer.zero_grad()
        
        for data_iter_step, (samples, targets) in enumerate(metric_logger.log_every(train_loader, print_freq, header)):
            step = data_iter_step // args.update_freq
            if step >= num_training_steps_per_epoch:
                continue
            it = epoch * num_training_steps_per_epoch + step
            
            # Update LR & WD
            if lr_schedule_values is not None or wd_schedule_values is not None:
                for i, param_group in enumerate(optimizer.param_groups):
                    if lr_schedule_values is not None:
                        param_group["lr"] = lr_schedule_values[it] * param_group.get("lr_scale", 1.0)
                    if wd_schedule_values is not None and param_group["weight_decay"] > 0:
                        param_group["weight_decay"] = wd_schedule_values[it]
            
            # Data preprocessing
            samples = samples.float().to(device, non_blocking=False)
            samples = samples / 100  # Normalize to model's expected range
            # samples shape: (B, 18, 4, 200) -> (B, 18, 4, 200) (already correct format)
            targets = targets.float().to(device, non_blocking=False)
            
            with torch.cuda.amp.autocast():
                outputs = model(samples, input_chans=input_chans)
                loss = criterion(outputs, targets)
            
            loss_value = loss.item()
            if not math.isfinite(loss_value):
                print(f"Loss is {loss_value} at step {data_iter_step}")
                continue
            
            loss /= args.update_freq
            grad_norm = loss_scaler(loss, optimizer, clip_grad=args.clip_grad if args.clip_grad else None,
                                    parameters=model.parameters(), create_graph=False,
                                    update_grad=(data_iter_step + 1) % args.update_freq == 0)
            if (data_iter_step + 1) % args.update_freq == 0:
                optimizer.zero_grad()
            loss_scale_value = loss_scaler.state_dict()["scale"]
            
            metric_logger.update(loss=loss_value)
            metric_logger.update(lr=optimizer.param_groups[0]["lr"])
            metric_logger.update(grad_norm=grad_norm)
            metric_logger.update(loss_scale=loss_scale_value)
        
        train_stats = {k: meter.global_avg for k, meter in metric_logger.meters.items()}
        
        # Validation
        model.eval()
        val_pred = []
        val_true = []
        val_loss = 0.0
        val_count = 0
        
        for batch in val_loader:
            EEG = batch[0]
            target = batch[-1]
            EEG = EEG.float().to(device, non_blocking=False) / 100
            target = target.float().to(device, non_blocking=False)
            
            with torch.cuda.amp.autocast():
                output = model(EEG, input_chans=input_chans)
                loss = criterion(output, target)
            
            output = torch.softmax(output.detach().cpu(), dim=1).numpy()
            target = target.detach().cpu().numpy()
            val_pred.append(output)
            val_true.append(target)
            val_loss += loss.item() * EEG.shape[0]
            val_count += EEG.shape[0]
        
        val_pred = np.concatenate(val_pred, axis=0)
        val_true = np.concatenate(val_true, axis=0)
        val_loss = val_loss / val_count
        
        # Test
        test_pred = []
        test_true = []
        test_loss = 0.0
        test_count = 0
        
        for batch in test_loader:
            EEG = batch[0]
            target = batch[-1]
            EEG = EEG.float().to(device, non_blocking=False) / 100
            target = target.float().to(device, non_blocking=False)
            
            with torch.cuda.amp.autocast():
                output = model(EEG, input_chans=input_chans)
                loss = criterion(output, target)
            
            output = torch.softmax(output.detach().cpu(), dim=1).numpy()
            target = target.detach().cpu().numpy()
            test_pred.append(output)
            test_true.append(target)
            test_loss += loss.item() * EEG.shape[0]
            test_count += EEG.shape[0]
        
        test_pred = np.concatenate(test_pred, axis=0)
        test_true = np.concatenate(test_true, axis=0)
        test_loss = test_loss / test_count
        
        # Compute distribution metrics
        test_metrics = utils.compute_distribution_metrics(test_pred, test_true)
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_test_metrics = {k: v.copy() for k, v in test_metrics.items()}
        
        print(f"Epoch {epoch+1}/{args.epochs} - Val Loss: {val_loss:.4f}, Test Loss: {test_loss:.4f}")
    
    print(f"\nBest Test Results (based on best validation loss):")
    for metric_name, values in best_test_metrics.items():
        mean_val = np.mean(values)
        std_val = np.std(values)
        arrow = "↓" if metric_name in ['chebyshev', 'clark', 'canberra', 'kl'] else "↑"
        print(f"  {metric_name.upper()} ({arrow}): {mean_val:.4f} ± {std_val:.4f}")
    
    return best_test_metrics


def main():
    args = get_args()
    
    # Define seeds to run (3 seeds: 0, 1, 2)
    # If seed is not specified, run all 3 seeds
    # If seed is specified, run only that seed
    if args.seed is None:
        seeds = [0, 1, 2]
    else:
        seeds = [args.seed]
    
    # Collect results from all seeds
    all_seed_results = []
    all_seed_metrics = {
        'chebyshev': [],
        'clark': [],
        'canberra': [],
        'kl': [],
        'cosine': [],
        'intersection': []
    }
    
    for seed_idx, seed in enumerate(seeds):
        print(f"\n{'='*60}")
        print(f"Running with SEED = {seed} ({seed_idx + 1}/{len(seeds)})")
        print(f"{'='*60}")
        
        # Set random seed
        torch.manual_seed(seed)
        np.random.seed(seed)
        cudnn.benchmark = True
        
        device = torch.device(args.device)
        
        # Get all subject IDs (1-61)
        all_subject_ids = list(range(1, 62))  # 61 subjects
        
        # Shuffle subject IDs for random split (using seed for reproducibility)
        rng = np.random.RandomState(seed)
        all_subject_ids = rng.permutation(all_subject_ids).tolist()
        
        # Split subjects by 7:1.5:1.5 ratio
        # 61 * 0.7 ≈ 42.7 ≈ 43 (train)
        # 61 * 0.15 ≈ 9.15 ≈ 9 (val)
        # 61 * 0.15 ≈ 9.15 ≈ 9 (test)
        # Total: 43 + 9 + 9 = 61
        n_train = int(len(all_subject_ids) * 0.7)
        n_val = int(len(all_subject_ids) * 0.15)
        n_test = len(all_subject_ids) - n_train - n_val
        
        train_subject_ids = all_subject_ids[:n_train]
        val_subject_ids = all_subject_ids[n_train:n_train + n_val]
        test_subject_ids = all_subject_ids[n_train + n_val:]
        
        print(f"\nSubject split (7:1.5:1.5) for seed {seed}:")
        print(f"  Train: {len(train_subject_ids)} subjects")
        print(f"  Val: {len(val_subject_ids)} subjects")
        print(f"  Test: {len(test_subject_ids)} subjects")
        print(f"  Train subjects: {sorted(train_subject_ids)}")
        print(f"  Val subjects: {sorted(val_subject_ids)}")
        print(f"  Test subjects: {sorted(test_subject_ids)}")
        
        # Create output directory for this seed
        seed_output_dir = os.path.join(args.output_dir, f'seed_{seed}') if len(seeds) > 1 else args.output_dir
        args_seed = argparse.Namespace(**vars(args))
        args_seed.output_dir = seed_output_dir
        args_seed.seed = seed
        
        # Create datasets
        train_dataset, val_dataset, test_dataset = utils.prepare_DMER_dataset(
            args.dataset_path, train_subject_ids, val_subject_ids, test_subject_ids
        )
        
        if len(train_dataset) == 0 or len(test_dataset) == 0:
            print(f"Error: Empty dataset for seed {seed}, skipping...")
            continue
        
        # Train model
        print(f"\n{'='*60}")
        print(f"Training on DMER Dataset (Seed {seed})")
        print(f"{'='*60}")
        
        test_metrics = train_fold(args_seed, train_dataset, val_dataset, test_dataset, fold_idx=seed_idx)
        
        # Calculate results for this seed
        seed_results = {}
        for metric_name, values in test_metrics.items():
            mean_val = np.mean(values)
            std_val = np.std(values)
            seed_results[metric_name] = {'mean': mean_val, 'std': std_val}
            all_seed_metrics[metric_name].append(mean_val)  # Collect mean across seeds
        
        print(f"\n{'='*60}")
        print(f"Results for Seed {seed}")
        print(f"{'='*60}")
        for metric_name, result in seed_results.items():
            arrow = "↓" if metric_name in ['chebyshev', 'clark', 'canberra', 'kl'] else "↑"
            print(f"{metric_name.upper()} ({arrow}): {result['mean']:.4f} ± {result['std']:.4f}")
        
        # Save individual seed results
        if seed_output_dir:
            os.makedirs(seed_output_dir, exist_ok=True)
            seed_result_data = {
                'seed': seed,
                'subject_split': {
                    'train': sorted(train_subject_ids),
                    'val': sorted(val_subject_ids),
                    'test': sorted(test_subject_ids),
                    'train_count': len(train_subject_ids),
                    'val_count': len(val_subject_ids),
                    'test_count': len(test_subject_ids)
                },
                'final_results': {k: {'mean': float(v['mean']), 'std': float(v['std'])} 
                                 for k, v in seed_results.items()}
            }
            with open(os.path.join(seed_output_dir, 'dmer_results.json'), 'w') as f:
                json.dump(seed_result_data, f, indent=2)
            print(f"\nResults saved to {os.path.join(seed_output_dir, 'dmer_results.json')}")
        
        all_seed_results.append({
            'seed': seed,
            'results': seed_results,
            'subject_split': {
                'train': sorted(train_subject_ids),
                'val': sorted(val_subject_ids),
                'test': sorted(test_subject_ids)
            }
        })
    
    # Calculate average results across all seeds
    if len(seeds) > 1:
        print(f"\n{'='*60}")
        print(f"Average Results Across {len(seeds)} Seeds")
        print(f"{'='*60}")
        
        final_results = {}
        for metric_name, seed_means in all_seed_metrics.items():
            if len(seed_means) > 0:
                mean_across_seeds = np.mean(seed_means)
                std_across_seeds = np.std(seed_means)
                final_results[metric_name] = {
                    'mean': float(mean_across_seeds),
                    'std': float(std_across_seeds)
                }
                arrow = "↓" if metric_name in ['chebyshev', 'clark', 'canberra', 'kl'] else "↑"
                print(f"{metric_name.upper()} ({arrow}): {mean_across_seeds:.4f} ± {std_across_seeds:.4f}")
        
        print("="*60)
        
        # Save aggregated results
        if args.output_dir:
            os.makedirs(args.output_dir, exist_ok=True)
            # Convert all numpy types to Python native types
            def convert_to_serializable(obj):
                if isinstance(obj, np.integer):
                    return int(obj)
                elif isinstance(obj, np.floating):
                    return float(obj)
                elif isinstance(obj, np.ndarray):
                    return obj.tolist()
                elif isinstance(obj, dict):
                    return {key: convert_to_serializable(value) for key, value in obj.items()}
                elif isinstance(obj, list):
                    return [convert_to_serializable(item) for item in obj]
                return obj
            
            aggregated_results = {
                'seeds_used': seeds,
                'num_seeds': len(seeds),
                'final_results': final_results,
                'individual_seed_results': [
                    {
                        'seed': r['seed'],
                        'results': {k: {'mean': float(v['mean']), 'std': float(v['std'])} 
                                   for k, v in r['results'].items()},
                        'subject_split': r['subject_split']
                    } for r in all_seed_results
                ]
            }
            aggregated_results = convert_to_serializable(aggregated_results)
            with open(os.path.join(args.output_dir, 'dmer_results_aggregated.json'), 'w') as f:
                json.dump(aggregated_results, f, indent=2)
            print(f"\nAggregated results saved to {os.path.join(args.output_dir, 'dmer_results_aggregated.json')}")


if __name__ == '__main__':
    main()

