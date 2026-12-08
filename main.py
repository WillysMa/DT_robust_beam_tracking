"""DT-assisted robust beam prediction: training (Algorithm 1) and testing.

Train and test:
    python main.py --real_root <scenario31> --dt_root <scenario31_DT>
Test a trained model only:
    python main.py --real_root <scenario31> --dt_root <scenario31_DT> --test_only --checkpoint runs/model_best.pth
"""

import argparse
import json
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset import RealDTDataset
from model import BeamPredictor


def parse_args():
    p = argparse.ArgumentParser()
    # Data
    p.add_argument("--real_root", required=True, help="DeepSense 6G Scenario 31 folder")
    p.add_argument("--dt_root", required=True, help="DeepVerse 6G DT31 folder")
    p.add_argument("--real_train_csv", default="train_seqs_RA_s31.csv")
    p.add_argument("--real_val_csv", default="test_seqs_RA_s31.csv")
    p.add_argument("--dt_train_csv", default="train_seqs_dt31.csv")
    p.add_argument("--dt_val_csv", default="test_seqs_dt31.csv")
    p.add_argument("--seq_len", type=int, default=8, help="observed slots, L past + current")
    p.add_argument("--num_future", type=int, default=3, help="J future slots")
    p.add_argument("--num_beams", type=int, default=64)
    # Training
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--lr", type=float, default=8e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--lam", type=float, default=0.2, help="soft-label loss weight lambda")
    p.add_argument("--temperature", type=float, default=2.0, help="soft-label temperature")
    p.add_argument("--p_min", type=float, default=0.0)
    p.add_argument("--p_max", type=float, default=0.7)
    p.add_argument("--warmup_epochs", type=int, default=5)
    p.add_argument("--T_0", type=int, default=10, help="cosine warm-restart period")
    p.add_argument("--eta_min", type=float, default=2.5e-6)
    p.add_argument("--patience", type=int, default=20, help="early-stopping patience in epochs")
    p.add_argument("--val_repeats", type=int, default=3, help="random-mask repeats per validation")
    p.add_argument("--grad_clip", type=float, default=10.0)
    p.add_argument("--seed", type=int, default=0)
    # Testing
    p.add_argument("--test_p", type=float, nargs="+", default=[0.0, 0.1, 0.3, 0.5, 0.7])
    p.add_argument("--mask_seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--test_only", action="store_true")
    p.add_argument("--checkpoint", default="")
    p.add_argument("--out_dir", default="runs")
    p.add_argument("--num_workers", type=int, default=4)
    return p.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------- missing observations
def sample_availability(batch_size, seq_len, p_min, p_max, device, generator=None):
    """Algorithm 1, step 7: p_w ~ U(p_min, p_max), a_w[tau] ~ Bernoulli(1 - p_w). True = real image available."""
    p = torch.empty(batch_size, 1).uniform_(p_min, p_max, generator=generator)
    return (torch.rand(batch_size, seq_len, generator=generator) >= p).to(device)


def dt_replace(real, dt, avail):
    """Eq. (4): keep available real images, replace missing ones by their time-aligned DT images."""
    return torch.where(avail[:, :, None, None, None], real, dt)


# ---------------------------------------------------------------- losses and metrics
def focal_loss(logits, target, gamma=2.0):
    ce = F.cross_entropy(logits, target, reduction="none")
    return ((1 - torch.exp(-ce)) ** gamma * ce).mean()


def training_loss(logits, hard, soft, lam):
    """L_tr = (1 - lambda) L_hard + lambda L_soft, over all horizons."""
    logits = logits.flatten(0, 1)
    l_hard = focal_loss(logits, hard.flatten())
    l_soft = -(soft.flatten(0, 1) * F.log_softmax(logits, dim=-1)).sum(-1).mean()
    return (1 - lam) * l_hard + lam * l_soft


def metrics(logits, labels, ks=(1, 3, 5), delta=5):
    """Per-horizon Top-k accuracy and distance-based accuracy (DBA, from the Top-3 beams)."""
    out = {}
    order = logits.argsort(dim=-1, descending=True)                     # [N, J+1, C]
    for k in ks:
        out[f"top{k}"] = (order[..., :k] == labels[..., None]).any(-1).float().mean(0)
    dist = (order[..., :3] - labels[..., None]).abs().float() / delta
    out["dba"] = 1 - dist.clamp(max=1).min(-1).values.mean(0)
    return {k: v.tolist() for k, v in out.items()}


# ---------------------------------------------------------------- train / evaluate
@torch.no_grad()
def evaluate(model, loader, device, mask_fn):
    """mask_fn(offset, batch_size, seq_len) -> availability mask of the batch."""
    model.eval()
    all_logits, all_labels, loss, offset = [], [], 0.0, 0
    for real, dt, hard, _ in loader:
        real, dt, hard = real.to(device), dt.to(device), hard.to(device)
        avail = mask_fn(offset, real.shape[0], real.shape[1]).to(device)
        offset += real.shape[0]
        logits = model(dt_replace(real, dt, avail))
        loss += focal_loss(logits.flatten(0, 1), hard.flatten()).item() * real.shape[0]
        all_logits.append(logits.cpu())
        all_labels.append(hard.cpu())
    return loss / offset, metrics(torch.cat(all_logits), torch.cat(all_labels))


def set_lr(epoch, optimizer, scheduler, args):
    """Linear warm-up from eta_min to lr, then cosine annealing with warm restarts."""
    if epoch < args.warmup_epochs:
        frac = epoch / max(args.warmup_epochs - 1, 1)
        for g in optimizer.param_groups:
            g["lr"] = args.eta_min + (args.lr - args.eta_min) * frac
    else:
        scheduler.step(epoch - args.warmup_epochs)


def train(model, train_loader, val_loader, device, args):
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=args.T_0, eta_min=args.eta_min)
    best_loss, bad_epochs = float("inf"), 0
    best_path = os.path.join(args.out_dir, "model_best.pth")
    for epoch in range(args.epochs):
        set_lr(epoch, optimizer, scheduler, args)
        model.train()
        total = 0.0
        for real, dt, hard, soft in train_loader:
            real, dt, hard, soft = real.to(device), dt.to(device), hard.to(device), soft.to(device)
            avail = sample_availability(real.shape[0], real.shape[1], args.p_min, args.p_max, device)
            logits = model(dt_replace(real, dt, avail))
            loss = training_loss(logits, hard, soft, args.lam)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            total += loss.item()

        # Step 13: validation with the same stochastic missing pattern, hard-label loss only.
        rand_mask = lambda _o, b, t: sample_availability(b, t, args.p_min, args.p_max, device)
        val_loss = np.mean([evaluate(model, val_loader, device, rand_mask)[0] for _ in range(args.val_repeats)])
        print(f"epoch {epoch:3d}  lr {optimizer.param_groups[0]['lr']:.2e}  "
              f"train loss {total / len(train_loader):.4f}  val loss {val_loss:.4f}")

        # Steps 14-16 and early stopping.
        if val_loss < best_loss - 1e-4:
            best_loss, bad_epochs = val_loss, 0
            torch.save(model.state_dict(), best_path)
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"early stopping at epoch {epoch}")
                break
    return best_path


def test(model, loader, device, args):
    """Test at fixed missing rates p; masks are fixed per sample and seed so every model sees the same masks."""
    n = len(loader.dataset)
    results = {}
    for p in args.test_p:
        runs = []
        for s in args.mask_seeds:
            g = torch.Generator().manual_seed(s)
            masks = torch.rand(n, args.seq_len, generator=g) >= p
            _, m = evaluate(model, loader, device, lambda o, b, t: masks[o:o + b])
            runs.append(m)
        results[p] = {k: np.mean([r[k] for r in runs], axis=0).tolist() for k in runs[0]}
        line = "  ".join(f"A{k}={100 * np.mean(v):.2f}" for k, v in results[p].items())
        print(f"p={p:.1f}  {line}   per slot Top-1: {np.round(100 * np.array(results[p]['top1']), 2).tolist()}")
    return results


def main():
    args = parse_args()
    set_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def make(real_csv, dt_csv):
        return RealDTDataset(args.real_root, real_csv, args.dt_root, dt_csv,
                             args.seq_len, args.num_future, args.temperature)

    val_set = make(args.real_val_csv, args.dt_val_csv)
    val_loader = DataLoader(val_set, args.batch_size, shuffle=False, num_workers=args.num_workers)
    model = BeamPredictor(args.num_beams, args.num_future + 1, args.seq_len).to(device)

    if args.test_only:
        ckpt = args.checkpoint
    else:
        train_set = make(args.real_train_csv, args.dt_train_csv)
        train_loader = DataLoader(train_set, args.batch_size, shuffle=True, num_workers=args.num_workers)
        ckpt = train(model, train_loader, val_loader, device, args)

    model.load_state_dict(torch.load(ckpt, map_location=device))
    results = test(model, val_loader, device, args)
    with open(os.path.join(args.out_dir, "results.json"), "w") as f:
        json.dump({"args": vars(args), "results": results}, f, indent=2)


if __name__ == "__main__":
    main()
