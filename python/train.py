#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from denoiser.dataset import RenderPairDataset
from denoiser.model import DenoiseUNet, unpack_radiance


def relative_l1(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return torch.mean(torch.abs(pred - target) / (target.detach().abs() + 0.1))


def batch_loss(model: DenoiseUNet, batch: dict, device: torch.device) -> torch.Tensor:
    feat = batch["feat"].to(device)
    target_log = batch["target_log"].to(device)
    pred_log = model(feat)
    pred = unpack_radiance(pred_log)
    target = unpack_radiance(target_log)
    loss = relative_l1(pred, target)
    loss = loss + 0.25 * torch.mean(torch.abs(pred_log - target_log))
    pred_tm = pred / (1.0 + pred)
    target_tm = target / (1.0 + target)
    loss = loss + torch.mean(torch.abs(pred_tm - target_tm))
    return loss


def eval_loader(model: DenoiseUNet, loader: DataLoader | None, device: torch.device) -> float | None:
    if loader is None:
        return None
    model.eval()
    total = 0.0
    n = 0
    with torch.no_grad():
        for batch in loader:
            total += float(batch_loss(model, batch, device).item())
            n += 1
    return total / max(n, 1)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/dataset")
    p.add_argument("--out", default="checkpoints/denoiser.pt")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--device", default="cpu")
    p.add_argument("--crop", type=int, default=0)
    p.add_argument("--patience", type=int, default=0, help="early stop after this many epochs without val improvement")
    p.add_argument("--min-delta", type=float, default=1e-4)
    args = p.parse_args()

    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    train_ds = RenderPairDataset(args.data, "train", augment=True, crop=args.crop)
    val_ds = RenderPairDataset(args.data, "val", augment=False, crop=args.crop)
    held_ds = RenderPairDataset(args.data, "heldout", augment=False, crop=0)
    if len(train_ds) == 0:
        raise SystemExit("no training pairs")
    train_loader = DataLoader(train_ds, batch_size=min(args.batch, len(train_ds)), shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False) if len(val_ds) else None
    held_loader = DataLoader(held_ds, batch_size=1, shuffle=False) if len(held_ds) else None

    model = DenoiseUNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1))
    history = []
    best_val = float("inf")
    best_state = None
    stale = 0
    t0 = time.perf_counter()
    stopped_epoch = args.epochs
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        n = 0
        for batch in train_loader:
            loss = batch_loss(model, batch, device)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.item()) * batch["feat"].size(0)
            n += batch["feat"].size(0)
        train_loss = total / max(n, 1)
        val_loss = eval_loader(model, val_loader, device)
        sched.step()
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "lr": float(opt.param_groups[0]["lr"]),
            }
        )
        print(f"epoch={epoch} train_loss={train_loss:.6f} val_loss={val_loss} lr={opt.param_groups[0]['lr']:.6e}")
        monitor = val_loss if val_loss is not None else train_loss
        if monitor < best_val - args.min_delta:
            best_val = monitor
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if args.patience > 0 and stale >= args.patience:
                stopped_epoch = epoch
                print(f"early_stop epoch={epoch} best_val={best_val:.6f}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    held_loss = eval_loader(model, held_loader, device)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "in_channels": 10, "base": 32}, out)
    meta = {
        "epochs_requested": args.epochs,
        "epochs_ran": stopped_epoch,
        "device": str(device),
        "train_pairs": len(train_ds),
        "val_pairs": len(val_ds),
        "heldout_pairs": len(held_ds),
        "heldout_loss": held_loss,
        "best_val": best_val,
        "crop": args.crop,
        "seconds": time.perf_counter() - t0,
        "history": history,
        "checkpoint": str(out),
    }
    Path(str(out) + ".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({k: meta[k] for k in ("epochs_ran", "device", "seconds", "train_pairs", "val_pairs", "heldout_pairs", "heldout_loss")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
