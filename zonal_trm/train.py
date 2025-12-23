from __future__ import annotations
import argparse
from typing import List

import torch
from torch.utils.data import DataLoader

from trm.model import TRMConfig, TRMCore, ZonalTRM
from trm.tasks import CopyTokensDataset


def parse_floats(s: str) -> List[float]:
    return [float(x.strip()) for x in s.split(",") if x.strip()]

def parse_ints(s: str) -> List[int]:
    return [int(x.strip()) for x in s.split(",") if x.strip()]

@torch.no_grad()
def accuracy_seq(y_logits: torch.Tensor, target: torch.Tensor) -> float:
    pred = y_logits.argmax(dim=-1)
    return (pred == target).all(dim=-1).float().mean().item()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["baseline", "zonal_hard", "chairman"], default="baseline")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    ap.add_argument("--vocab_size", type=int, default=64)
    ap.add_argument("--seq_len", type=int, default=32)
    ap.add_argument("--d_model", type=int, default=256)
    ap.add_argument("--n_layers", type=int, default=2)
    ap.add_argument("--n_heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1)

    ap.add_argument("--n_inner", type=int, default=4)
    ap.add_argument("--T_outer", type=int, default=4)
    ap.add_argument("--N_sup", type=int, default=8)

    ap.add_argument("--regions", type=int, default=4)
    ap.add_argument("--coverage", type=str, default="1.0,0.75,0.5,0.25")
    ap.add_argument("--drop", type=str, default="0.0,0.05,0.1,0.2")
    ap.add_argument("--n_inner_regions", type=str, default="1,2,4,8")
    ap.add_argument("--T_outer_regions", type=str, default="4,4,4,4")

    ap.add_argument("--entropy_reg", type=float, default=0.01)
    ap.add_argument("--z_div_reg", type=float, default=0.01)

    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--log_every", type=int, default=50)

    args = ap.parse_args()
    device = torch.device(args.device)

    train_ds = CopyTokensDataset(n_samples=20000, seq_len=args.seq_len, vocab_size=args.vocab_size, seed=1)
    val_ds   = CopyTokensDataset(n_samples=2000, seq_len=args.seq_len, vocab_size=args.vocab_size, seed=2)
    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True, drop_last=True)
    val_dl   = DataLoader(val_ds, batch_size=args.batch, shuffle=False, drop_last=False)

    cfg = TRMConfig(
        vocab_size=args.vocab_size,
        seq_len=args.seq_len,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        dropout=args.dropout,
        n_inner=args.n_inner,
        T_outer=args.T_outer,
        N_sup=args.N_sup,
    )

    if args.mode == "baseline":
        model = TRMCore(cfg).to(device)
    else:
        R = args.regions
        cov = parse_floats(args.coverage)
        drp = parse_floats(args.drop)
        nin = parse_ints(args.n_inner_regions)
        tout = parse_ints(args.T_outer_regions)

        def fit_len(lst, fill):
            if len(lst) >= R:
                return lst[:R]
            return lst + [fill] * (R - len(lst))

        cfg.regions = R
        cfg.coverage = fit_len(cov, 1.0)
        cfg.drop = fit_len(drp, 0.0)
        cfg.n_inner_per_region = fit_len(nin, cfg.n_inner)
        cfg.T_outer_per_region = fit_len(tout, cfg.T_outer)

        cfg.use_router = (args.mode == "chairman")
        cfg.entropy_reg = args.entropy_reg if cfg.use_router else 0.0
        cfg.z_div_reg = args.z_div_reg if cfg.use_router else 0.0

        model = ZonalTRM(cfg).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    train_it = iter(train_dl)

    for step in range(1, args.steps + 1):
        try:
            x, y = next(train_it)
        except StopIteration:
            train_it = iter(train_dl)
            x, y = next(train_it)

        x = x.to(device)
        y = y.to(device)

        model.train()
        opt.zero_grad(set_to_none=True)

        if args.mode == "baseline":
            out = model(x, y)
            loss = out["loss_y"]
        else:
            out = model(x, y, inference=False)
            loss = out["loss_total"]

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % args.log_every == 0 or step == 1:
            model.eval()
            with torch.no_grad():
                vx, vy = next(iter(val_dl))
                vx, vy = vx.to(device), vy.to(device)

                if args.mode == "baseline":
                    vout = model(vx, vy)
                    yacc = accuracy_seq(vout["y_logits"], vy)
                    print(f"[{step:04d}] loss={loss.item():.4f}  val_acc={yacc*100:.1f}%")
                else:
                    vpred = model(vx, vy, inference=True)
                    yacc = accuracy_seq(vpred["y_logits"], vy)
                    print(f"[{step:04d}] loss={loss.item():.4f}  val_acc={yacc*100:.1f}%  (mode={args.mode})")

    print("Done.")

if __name__ == "__main__":
    main()
