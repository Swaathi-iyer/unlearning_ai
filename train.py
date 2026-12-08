"""Train originals and oracles with the shared recipe.

Original:  python train.py --config configs/prostate.yaml --seed 0
Oracle:    python train.py --config configs/prostate.yaml --seed 100 --request siteC
Pilot:     python train.py --config configs/prostate.yaml --seed 0 --epochs 80 --sched constant --tag pilot

The saved model is always the LAST epoch (fixed epoch count, no best-val selection),
so validation data never influences the weights.
"""
import argparse
import json
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from data.seg_dataset import SegDataset, forget_mask, load_split
from models.losses import dice_per_image, seg_loss
from models.unet import build_unet


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def load_request(dataset, name):
    with open(f"requests/{dataset}.yaml") as fh:
        reqs = yaml.safe_load(fh)
    if name not in reqs:
        raise KeyError(f"request '{name}' not in requests/{dataset}.yaml: {list(reqs)}")
    return reqs[name]


@torch.no_grad()
def dice_on(model, df, cfg, device):
    """Mean per-image Dice on the rows of df."""
    if len(df) == 0:
        return float("nan")
    loader = DataLoader(SegDataset(df, cfg["root"], cfg["image_size"]),
                        batch_size=32, shuffle=False, num_workers=cfg["num_workers"])
    model.eval()
    out = []
    for x, y in loader:
        with torch.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
            logits = model(x.to(device, non_blocking=True))
        out.append(dice_per_image(logits, y.to(device)).cpu())
    return torch.cat(out).mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--request", default=None, help="forget request name -> trains an oracle")
    ap.add_argument("--epochs", type=int, default=None, help="override config (pilot only)")
    ap.add_argument("--sched", choices=["cosine", "constant"], default="cosine")
    ap.add_argument("--encoder_weights", default=None, help="'none' for the from-scratch ablation")
    ap.add_argument("--tag", default="", help="extra name part, e.g. pilot or scratch")
    ap.add_argument("--out", default="/kaggle/working/checkpoints")
    args = ap.parse_args()

    with open(args.config) as fh:
        cfg = yaml.safe_load(fh)
    epochs = args.epochs or cfg["epochs"]
    assert epochs, "epochs is null in the config: run the pilot first, then fix it"
    enc_w = cfg["encoder_weights"] if args.encoder_weights is None else \
        (None if args.encoder_weights.lower() == "none" else args.encoder_weights)

    kind = f"{args.request}_oracle" if args.request else "original"
    run = "_".join(p for p in [cfg["name"], kind, args.tag] if p) + f"_seed{args.seed}"
    os.makedirs(args.out, exist_ok=True)
    last_path = os.path.join(args.out, f"{run}_last.pt")
    final_path = os.path.join(args.out, f"{run}.pt")
    log_path = os.path.join(args.out, f"{run}_log.csv")

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ---- data -------------------------------------------------------------
    train_df = load_split(cfg["csv"], split="train")
    request = None
    if args.request:
        request = load_request(cfg["name"], args.request)
        n_before = len(train_df)
        train_df = train_df[~forget_mask(train_df, request)].reset_index(drop=True)
        print(f"oracle for {args.request}: removed {n_before - len(train_df)} forget images")
    val_df = load_split(cfg["csv"], split="val")
    test_df = load_split(cfg["csv"], split="test")

    g = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        SegDataset(train_df, cfg["root"], cfg["image_size"], augment=True),
        batch_size=cfg["batch_size"], shuffle=True, drop_last=True, generator=g,
        num_workers=cfg["num_workers"], pin_memory=True, persistent_workers=cfg["num_workers"] > 0)

    # ---- model ------------------------------------------------------------
    model = build_unet(cfg["classes"], enc_w).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs) if args.sched == "cosine" else None
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    start_epoch, log = 0, []
    if os.path.exists(last_path):                       # resume after a Kaggle session dies
        ck = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        if sched and ck["sched"]:
            sched.load_state_dict(ck["sched"])
        start_epoch, log = ck["epoch"] + 1, ck["log"]
        torch.set_rng_state(ck["rng"]); g.set_state(ck["gen"])
        print(f"resumed {run} from epoch {start_epoch}")

    print(f"run {run} | train {len(train_df)} | val {len(val_df)} | test {len(test_df)} | "
          f"epochs {epochs} | sched {args.sched} | encoder {enc_w} | device {device}")

    # ---- train ------------------------------------------------------------
    t_run = time.time()
    for epoch in range(start_epoch, epochs):
        t0 = time.time()
        model.train()
        tot, n = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
                logits = model(x)
            loss = seg_loss(logits, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += loss.item() * len(x); n += len(x)
        if sched:
            sched.step()

        val_dice = dice_on(model, val_df, cfg, device)
        row = {"epoch": epoch + 1, "train_loss": tot / n, "val_dice": val_dice,
               "lr": opt.param_groups[0]["lr"], "epoch_sec": time.time() - t0}
        log.append(row)
        print(f"epoch {epoch + 1:3d}/{epochs}  loss {row['train_loss']:.4f}  "
              f"val Dice {val_dice:.4f}  {row['epoch_sec']:.1f}s", flush=True)
        pd.DataFrame(log).to_csv(log_path, index=False)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict() if sched else None, "scaler": scaler.state_dict(),
                    "epoch": epoch, "log": log, "rng": torch.get_rng_state(), "gen": g.get_state()},
                   last_path)

    # ---- final model + summary ------------------------------------------------
    torch.save(model.state_dict(), final_path)
    summary = {
        "run": run, "seed": args.seed, "request": args.request, "epochs": epochs,
        "sched": args.sched, "encoder_weights": enc_w,
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "train_wall_sec_this_session": time.time() - t_run,
        "train_wall_sec_total": float(sum(r["epoch_sec"] for r in log)),
        "val_dice": dice_on(model, val_df, cfg, device),
        "test_dice": dice_on(model, test_df, cfg, device),
        "test_dice_per_site": {s: dice_on(model, test_df[test_df.site == s], cfg, device)
                               for s in sorted(test_df.site.unique())},
    }
    if request is not None:
        full_train = load_split(cfg["csv"], split="train")
        summary["forget_dice"] = dice_on(model, full_train[forget_mask(full_train, request)], cfg, device)
    with open(os.path.join(args.out, f"{run}_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
