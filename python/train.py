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


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/dataset")
    p.add_argument("--out", default="checkpoints/denoiser.pt")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    train_ds = RenderPairDataset(args.data, "train", augment=True)
    val_ds = RenderPairDataset(args.data, "val", augment=False)
    if len(train_ds) == 0:
        raise SystemExit("no training pairs")
    train_loader = DataLoader(train_ds, batch_size=min(args.batch, len(train_ds)), shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False) if len(val_ds) else None

    model = DenoiseUNet().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1))
    history = []
    t0 = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        n = 0
        for batch in train_loader:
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
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.item()) * feat.size(0)
            n += feat.size(0)
        train_loss = total / max(n, 1)
        val_loss = None
        if val_loader is not None:
            model.eval()
            vtotal = 0.0
            vn = 0
            with torch.no_grad():
                for batch in val_loader:
                    feat = batch["feat"].to(device)
                    target_log = batch["target_log"].to(device)
                    pred_log = model(feat)
                    pred = unpack_radiance(pred_log)
                    target = unpack_radiance(target_log)
                    loss = relative_l1(pred, target)
                    loss = loss + torch.mean(torch.abs(pred / (1.0 + pred) - target / (1.0 + target)))
                    vtotal += float(loss.item())
                    vn += 1
            val_loss = vtotal / max(vn, 1)
        sched.step()
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        print(f"epoch={epoch} train_loss={train_loss:.6f} val_loss={val_loss}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "in_channels": 10, "base": 32}, out)
    meta = {
        "epochs": args.epochs,
        "device": str(device),
        "train_pairs": len(train_ds),
        "val_pairs": len(val_ds),
        "seconds": time.perf_counter() - t0,
        "history": history,
        "checkpoint": str(out),
    }
    Path(str(out) + ".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({k: meta[k] for k in ("epochs", "device", "seconds", "train_pairs", "val_pairs")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
