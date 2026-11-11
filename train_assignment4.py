"""Train the Assignment 4 generative models on CIFAR-10 (resumable).

    python train_assignment4.py                 # EBM, then Diffusion
    python train_assignment4.py --model ebm --epochs 3

A checkpoint is written to checkpoints/ after every epoch, so an interrupted run continues
where it stopped. Final weights go to model/ and the per-epoch metrics to model/*_history.json,
which "5560 Assignment 4.ipynb" loads to show the training curves.
"""
import argparse
import json
import os
import time

import helper_lib  # noqa: F401  (OpenMP workaround before torch is imported)
import torch
import torch.nn as nn

from helper_lib.data_loader import get_cifar10_loader
from helper_lib.model import get_model
from helper_lib.trainer import train_diffusion, train_ebm

CKPT_DIR = "checkpoints"
DATA_DIR = "data/cifar10"

def save_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)

def load_checkpoint(name):
    path = os.path.join(CKPT_DIR, f"{name}.pt")
    return torch.load(path, map_location="cpu", weights_only=False) if os.path.exists(path) else None

def run_ebm(epochs, device):
    ebm = get_model("EBM").to(device)
    optimizer = torch.optim.Adam(ebm.model.parameters(), lr=1e-4, betas=(0.0, 0.999))
    history, start = {k: [] for k in ("loss", "reg", "cdiv", "real", "fake", "minutes")}, 0

    ckpt = load_checkpoint("ebm")
    if ckpt:
        ebm.model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        ebm.buffer.examples = list(torch.split(ckpt["buffer"].to(device), 1, dim=0))
        history, start = ckpt["history"], ckpt["epoch"]
        print(f"Resuming EBM from epoch {start}")

    loader = get_cifar10_loader(DATA_DIR, batch_size=128, train=True)
    for epoch in range(start, epochs):
        t0 = time.time()
        train_ebm(ebm, loader, optimizer=optimizer, device=device, epochs=1)
        for k, v in ebm.history.items():
            history[k].append(v[0])
        history["minutes"].append((time.time() - t0) / 60)
        print(f"[EBM] epoch {epoch+1}/{epochs} done in {history['minutes'][-1]:.1f} min", flush=True)

        torch.save({"model": ebm.model.state_dict(), "optimizer": optimizer.state_dict(),
                    "buffer": torch.cat(ebm.buffer.examples).cpu(), "history": history, "epoch": epoch + 1},
                   os.path.join(CKPT_DIR, "ebm.pt"))

    torch.save(ebm.model.state_dict(), "model/ebm_cifar10.pth")
    torch.save(torch.cat(ebm.buffer.examples[:64]).cpu(), "model/ebm_buffer_samples.pt")
    save_json("model/ebm_history.json", history)
    print("Saved model/ebm_cifar10.pth", flush=True)

def run_diffusion(epochs, device):
    diffusion = get_model("Diffusion")
    # Per-channel mean/std of the training images (in [-1, 1]) so the model sees mean 0, variance 1
    x = torch.cat([imgs for _, (imgs, _) in zip(range(20), get_cifar10_loader(DATA_DIR, 500, train=True, flip=False))])
    diffusion.set_normalizer(x.mean(dim=(0, 2, 3)), x.std(dim=(0, 2, 3)))
    diffusion.to(device)
    optimizer = torch.optim.AdamW(diffusion.network.parameters(), lr=1e-3, weight_decay=1e-4)
    history, start = {"train_loss": [], "val_loss": [], "minutes": []}, 0

    ckpt = load_checkpoint("diffusion")
    if ckpt:
        diffusion.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        history, start = ckpt["history"], ckpt["epoch"]
        print(f"Resuming Diffusion from epoch {start}")

    train_loader = get_cifar10_loader(DATA_DIR, batch_size=64, train=True)
    val_loader = get_cifar10_loader(DATA_DIR, batch_size=256, train=False)
    for epoch in range(start, epochs):
        t0 = time.time()
        train_diffusion(diffusion, train_loader, val_loader=val_loader, optimizer=optimizer,
                        loss_fn=nn.L1Loss(), device=device, epochs=1)
        history["train_loss"].append(diffusion.history["train_loss"][0])
        history["val_loss"].append(diffusion.history["val_loss"][0])
        history["minutes"].append((time.time() - t0) / 60)
        print(f"[Diffusion] epoch {epoch+1}/{epochs} done in {history['minutes'][-1]:.1f} min", flush=True)

        torch.save({"model": diffusion.state_dict(), "optimizer": optimizer.state_dict(),
                    "history": history, "epoch": epoch + 1}, os.path.join(CKPT_DIR, "diffusion.pt"))

    # Only ~2.3k steps per run: the EMA (decay 0.999) still carries ~10% of the random init, so generate
    # with the final weights instead (validation L1 0.17 vs 0.27 for the EMA network after 3 epochs)
    diffusion.sync_ema()
    torch.save(diffusion.state_dict(), "model/diffusion_cifar10.pth")
    save_json("model/diffusion_history.json", history)
    print("Saved model/diffusion_cifar10.pth", flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["ebm", "diffusion", "all"], default="all")
    parser.add_argument("--ebm-epochs", type=int, default=3)
    parser.add_argument("--diffusion-epochs", type=int, default=3)
    args = parser.parse_args()

    os.makedirs(CKPT_DIR, exist_ok=True)
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.model in ("ebm", "all"):
        run_ebm(args.ebm_epochs, device)
    if args.model in ("diffusion", "all"):
        run_diffusion(args.diffusion_epochs, device)
