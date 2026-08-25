#!/usr/bin/env python3
import argparse
import copy
import logging
import os
import pickle
import random
import time
from glob import glob
from typing import Tuple

import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader, Dataset, random_split

from Augmentation import random_augmentation
from diffusion import create_diffusion
from model import EEG_DiT_models, PCAEmbedder


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def create_logger(log_file: str) -> logging.Logger:
    logger = logging.getLogger("tuev_ssl_pretrain")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("[%(asctime)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


@torch.no_grad()
def update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float = 0.9999) -> None:
    ema_params = dict(ema_model.named_parameters())
    for name, param in model.named_parameters():
        if name in ema_params:
            ema_params[name].mul_(decay).add_(param.data, alpha=1.0 - decay)


class TUEVPretrainDataset(Dataset):
    """Unlabeled TUEV dataset for SSL pretraining, returning normalized (16, 1000)."""

    def __init__(self, data_root: str) -> None:
        train_files = sorted(glob(os.path.join(data_root, "processed_train", "*.pkl")))
        eval_files = sorted(glob(os.path.join(data_root, "processed_eval", "*.pkl")))
        self.files = train_files + eval_files
        if not self.files:
            raise FileNotFoundError(f"No pkl files found under {data_root}/processed_train or processed_eval")

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> torch.Tensor:
        with open(self.files[index], "rb") as f:
            sample = pickle.load(f)
        x = sample["signal"].astype(np.float32)  # (16, 1000), already 200Hz from preprocessing
        x = torch.from_numpy(x)
        mean = x.mean(dim=1, keepdim=True)
        std = x.std(dim=1, keepdim=True).clamp_min(1e-6)
        x = (x - mean) / std
        return x


def build_loaders(data_root: str, batch_size: int, num_workers: int, val_ratio: float, seed: int) -> Tuple[DataLoader, DataLoader]:
    dataset = TUEVPretrainDataset(data_root=data_root)
    val_size = max(1, int(len(dataset) * val_ratio))
    train_size = len(dataset) - val_size
    gen = torch.Generator().manual_seed(seed)
    train_set, val_set = random_split(dataset, [train_size, val_size], generator=gen)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    return train_loader, val_loader


def save_checkpoint(
    path: str,
    *,
    model: torch.nn.Module,
    ema_model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    global_step: int,
    best_val_loss: float,
    args_dict: dict,
    val_loss: float = None,
) -> None:
    ckpt = {
        "model": model.state_dict(),
        "ema": ema_model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "step": global_step,
        "best_val_loss": best_val_loss,
        "val_loss": val_loss,
        "args": args_dict,
    }
    tmp = path + ".tmp"
    torch.save(ckpt, tmp)
    os.replace(tmp, path)


def try_resume(
    resume_path: str,
    *,
    model: torch.nn.Module,
    ema_model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Tuple[int, int, float]:
    """
    Returns (start_epoch, global_step, best_val_loss).
    start_epoch is the next epoch to run (1-indexed).
    """
    if not resume_path:
        return 1, 0, float("inf")
    if not os.path.isfile(resume_path):
        raise FileNotFoundError(f"--resume not found: {resume_path}")
    ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"], strict=False)
    ema_model.load_state_dict(ckpt["ema"], strict=False)
    optimizer.load_state_dict(ckpt["optimizer"])
    for state in optimizer.state.values():
        for k, v in state.items():
            if torch.is_tensor(v):
                state[k] = v.to(device)
    epoch_done = int(ckpt.get("epoch", 0))
    global_step = int(ckpt.get("step", 0))
    best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
    return epoch_done + 1, global_step, best_val_loss


def main() -> None:
    parser = argparse.ArgumentParser(description="Self-supervised pretraining on TUEV using EEGDM (LDM + ViT encoder + DiT generator).")
    parser.add_argument("--data_dir", type=str, default="/data3/liyh/TUEV_refine")
    parser.add_argument("--save_ckpt", type=str, default="checkpoints/tuev_pretrain.ckpt")
    parser.add_argument("--latest_ckpt", type=str, default="checkpoints/tuev_pretrain_latest.ckpt")
    parser.add_argument("--resume", type=str, default="", help="Path to a latest checkpoint to resume from.")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--ema_decay", type=float, default=0.9999)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log_every_steps", type=int, default=50)
    parser.add_argument("--save_every_steps", type=int, default=500)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    save_dir = os.path.dirname(args.save_ckpt) or "."
    os.makedirs(save_dir, exist_ok=True)
    log_file = os.path.join(save_dir, "tuev_pretrain.log")
    logger = create_logger(log_file)

    logger.info("Starting TUEV SSL pretraining")
    logger.info(f"Data dir: {args.data_dir}")
    logger.info(f"Save checkpoint: {args.save_ckpt}")
    logger.info(f"Latest checkpoint: {args.latest_ckpt}")
    logger.info(f"Resume: {args.resume if args.resume else '(none)'}")
    logger.info(f"Device: {device}")

    train_loader, val_loader = build_loaders(
        data_root=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    logger.info(f"Train steps: {len(train_loader)} | Val steps: {len(val_loader)}")

    model = EEG_DiT_models["EEG_DiT_large"](
        input_size=1000,
        in_channels=16,
        segment_size=200,
        Encoder_type="EEG_ViT_large",
    ).to(device)
    ema_model = copy.deepcopy(model).to(device)
    for p in ema_model.parameters():
        p.requires_grad = False
    update_ema(ema_model, model, decay=0.0)

    diffusion = create_diffusion(timestep_respacing="")
    pca_encoder = PCAEmbedder(segment_size=200, num_components=20, hidden_size=512)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.999))

    start_epoch, global_step, best_val_loss = try_resume(
        args.resume, model=model, ema_model=ema_model, optimizer=optimizer, device=device
    )
    if global_step > 0:
        logger.info(f"Resumed from {args.resume}: start_epoch={start_epoch}, global_step={global_step}, best_val_loss={best_val_loss:.6f}")

    best_epoch = start_epoch - 1
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        epoch_loss_sum = 0.0
        epoch_steps = 0
        t0 = time.time()
        last_log_t = t0

        for step_in_epoch, x in enumerate(train_loader, start=1):
            x = x.to(device, non_blocking=True).float()
            y = x.clone().detach()
            y1, y2 = random_augmentation(x)
            y_comb = torch.cat([y, y1.to(device), y2.to(device)], dim=1)
            t = torch.randint(0, diffusion.num_timesteps, (x.shape[0],), device=device)
            x_tokens = pca_encoder.batch_pca_encoder(x)[0]
            model_kwargs = {"y": y_comb}

            optimizer.zero_grad(set_to_none=True)
            loss = diffusion.training_losses(model, x_tokens, t, model_kwargs)["loss"].mean()
            loss.backward()
            clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            update_ema(ema_model, model, decay=args.ema_decay)

            global_step += 1
            epoch_loss_sum += float(loss.item())
            epoch_steps += 1

            if args.log_every_steps > 0 and (global_step % args.log_every_steps == 0):
                now = time.time()
                dt = max(1e-6, now - last_log_t)
                steps_per_sec = args.log_every_steps / dt
                avg_loss = epoch_loss_sum / max(1, epoch_steps)
                logger.info(
                    f"Epoch {epoch:03d}/{args.epochs} | step {global_step} (epoch_step {step_in_epoch}/{len(train_loader)}) "
                    f"| loss={float(loss.item()):.6f} | epoch_avg_loss={avg_loss:.6f} | {steps_per_sec:.2f} steps/s"
                )
                last_log_t = now

            if args.save_every_steps > 0 and (global_step % args.save_every_steps == 0):
                save_checkpoint(
                    args.latest_ckpt,
                    model=model,
                    ema_model=ema_model,
                    optimizer=optimizer,
                    epoch=epoch,
                    global_step=global_step,
                    best_val_loss=best_val_loss,
                    val_loss=None,
                    args_dict=vars(args),
                )
                logger.info(f"Saved latest checkpoint to {args.latest_ckpt} (step={global_step})")

        train_loss = epoch_loss_sum / max(1, epoch_steps)
        epoch_time = time.time() - t0

        # Validation (EMA model)
        ema_model.eval()
        val_loss_sum = 0.0
        val_steps = 0
        with torch.no_grad():
            for x in val_loader:
                x = x.to(device, non_blocking=True).float()
                y = x.clone().detach()
                y1, y2 = random_augmentation(x)
                y_comb = torch.cat([y, y1.to(device), y2.to(device)], dim=1)
                t = torch.randint(0, diffusion.num_timesteps, (x.shape[0],), device=device)
                x_tokens = pca_encoder.batch_pca_encoder(x)[0]
                model_kwargs = {"y": y_comb}
                loss = diffusion.training_losses(ema_model, x_tokens, t, model_kwargs)["loss"].mean()
                val_loss_sum += float(loss.item())
                val_steps += 1
        val_loss = val_loss_sum / max(1, val_steps)

        logger.info(
            f"Epoch {epoch:03d}/{args.epochs} done | train_loss={train_loss:.6f} | val_loss={val_loss:.6f} "
            f"| epoch_time={epoch_time/60.0:.2f} min | global_step={global_step}"
        )

        # Always save latest at epoch end
        save_checkpoint(
            args.latest_ckpt,
            model=model,
            ema_model=ema_model,
            optimizer=optimizer,
            epoch=epoch,
            global_step=global_step,
            best_val_loss=best_val_loss,
            val_loss=val_loss,
            args_dict=vars(args),
        )
        logger.info(f"Saved latest checkpoint to {args.latest_ckpt} (epoch_end)")

        # Save best
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            save_checkpoint(
                args.save_ckpt,
                model=model,
                ema_model=ema_model,
                optimizer=optimizer,
                epoch=epoch,
                global_step=global_step,
                best_val_loss=best_val_loss,
                val_loss=val_loss,
                args_dict=vars(args),
            )
            logger.info(f"New best checkpoint saved to {args.save_ckpt} (best_val_loss={best_val_loss:.6f})")

    logger.info(f"Training completed. Best epoch: {best_epoch}, best val loss: {best_val_loss:.6f}, global_step={global_step}")


if __name__ == "__main__":
    main()
