"""M5 step 3: train the pilot network on self-play data (m5/gen.py).

The network learns to pick the move the search picked (policy: match the search's visit
distribution over the legal options) and to predict who wins (value). Uses the GPU if
PyTorch sees one.

    python m5/train.py --data data/m5/round0 --out m5/nets/round0

Prints, on held-out games: how often the net's top option is the search's move (overall and
for main-phase decisions), the policy loss, and the value loss / accuracy. The best
checkpoint (by held-out policy loss + value_weight × value loss) is saved as <out>/net.pt.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "harness"))
os.environ.setdefault("CPBOT_RUST", "1")

from data import Dataset  # noqa: E402
from model import PilotNet, card_feature_table  # noqa: E402


def losses(net, b, value_mix: float):
    logits, v = net(b)
    m = b["opt_mask"]
    logp = torch.log_softmax(logits.float(), -1)
    logp = torch.where(m, logp, torch.zeros_like(logp))
    pol = -(b["pi"] * logp).sum(-1).mean()
    target = (1 - value_mix) * b["result"] + value_mix * b["search_value"]
    val = F.binary_cross_entropy_with_logits(v.float(), target)
    return pol, val, logits, v


@torch.no_grad()
def evaluate(net, ds, idx, device, args, max_n=40000):
    net.eval()
    rng = np.random.default_rng(1)
    idx = rng.choice(idx, min(len(idx), max_n), replace=False) if len(idx) > max_n else idx
    tot = {"pol": 0.0, "val": 0.0, "top1": 0.0, "top1_main": 0.0, "n_main": 0, "vacc": 0.0, "brier": 0.0,
           "rand": 0.0, "n": 0}
    for s in range(0, len(idx), args.batch):
        bi = idx[s:s + args.batch]
        b = ds.batch(bi, device, tau=args.tau)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            pol, val, logits, v = losses(net, b, args.value_mix)
        n = len(bi)
        hit = (logits.argmax(-1) == b["chosen"]).float()
        main = b["kind"] == 1
        p = torch.sigmoid(v.float())
        r = b["result"]
        tot["pol"] += pol.item() * n
        tot["val"] += val.item() * n
        tot["top1"] += hit.sum().item()
        tot["top1_main"] += hit[main].sum().item()
        tot["n_main"] += int(main.sum().item())
        tot["vacc"] += (((p > 0.5) == (r > 0.5)) | (r == 0.5)).float().sum().item()
        tot["brier"] += ((p - r) ** 2).sum().item()
        tot["rand"] += (1.0 / b["opt_mask"].sum(-1).float()).sum().item()
        tot["n"] += n
    net.train()
    n = tot["n"]
    return {"policy_loss": tot["pol"] / n, "value_loss": tot["val"] / n, "match": tot["top1"] / n,
            "match_main": tot["top1_main"] / max(1, tot["n_main"]), "value_acc": tot["vacc"] / n,
            "brier": tot["brier"] / n, "random_match": tot["rand"] / n}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", default=[str(HERE.parent / "data" / "m5" / "round0")])
    ap.add_argument("--out", default=str(HERE / "nets" / "round0"))
    ap.add_argument("--epochs", type=float, default=4)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--value-mix", type=float, default=0.3,
                    help="value target = (1-mix)*game result + mix*search value")
    ap.add_argument("--value-weight", type=float, default=0.5)
    ap.add_argument("--tau", type=float, default=0.25,
                    help="policy target = search visits^(1/tau), normalised: the search spreads its visits "
                         "almost evenly, so a low tau leans the target toward the options it liked most")
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--max-shards", type=int, default=None)
    ap.add_argument("--init", default=None, help="start from this network (e.g. the previous round's net.pt)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else
                                 " (no GPU found: training will be slow)"), flush=True)
    import cprust
    from gauntlet import ENGINE  # noqa: F401  (sets up the engine path)
    from cpbot import default_db
    info = cprust.encoding_info()
    table, vocab = card_feature_table(default_db())

    ds = Dataset(args.data, args.max_shards)
    tr, va = ds.split()
    print(f"train {len(tr)} decisions, held-out {len(va)}", flush=True)

    net = PilotNet(table, info, d=args.d, layers=args.layers).to(device)
    if args.init:
        ck = torch.load(args.init, map_location=device, weights_only=False)
        net.load_state_dict(ck["state"])
        print(f"starting from {args.init}", flush=True)
    print(f"network: {sum(p.numel() for p in net.parameters()) / 1e6:.2f}M parameters", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.wd)
    steps = int(math.ceil(len(tr) / args.batch * args.epochs))
    warm = min(1000, steps // 20 + 1)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "metrics.jsonl", "a")

    def save(path, metrics):
        torch.save({"state": net.state_dict(), "cfg": net.cfg, "encoding": info, "vocab": vocab,
                    "args": vars(args), "metrics": metrics}, path)

    best = float("inf")
    rng = np.random.default_rng(args.seed)
    t0 = time.time()
    step = 0
    run = {"pol": 0.0, "val": 0.0, "n": 0}
    while step < steps:
        perm = rng.permutation(tr)
        for s in range(0, len(perm) - args.batch + 1, args.batch):
            if step >= steps:
                break
            b = ds.batch(perm[s:s + args.batch], device, tau=args.tau)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                pol, val, _, _ = losses(net, b, args.value_mix)
                loss = pol + args.value_weight * val
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            run["pol"] += pol.item()
            run["val"] += val.item()
            run["n"] += 1
            if step % args.eval_every == 0 or step == steps:
                m = evaluate(net, ds, va, device, args)
                el = time.time() - t0
                m.update(step=step, epoch=step * args.batch / len(tr), secs=round(el),
                         train_policy_loss=run["pol"] / run["n"], train_value_loss=run["val"] / run["n"])
                run = {"pol": 0.0, "val": 0.0, "n": 0}
                log.write(json.dumps(m) + "\n")
                log.flush()
                tag = ""
                score = m["policy_loss"] + args.value_weight * m["value_loss"]
                if score < best:
                    best = score
                    save(out / "net.pt", m)
                    tag = "  (saved)"
                print(f"step {step}/{steps} (epoch {m['epoch']:.2f}, {el / 60:.0f} min, ~{el / step * (steps - step) / 60:.0f} min left): "
                      f"picks the search's move {m['match']:.1%} (main phase {m['match_main']:.1%}; random {m['random_match']:.1%}), "
                      f"policy loss {m['policy_loss']:.3f}, value loss {m['value_loss']:.3f}, "
                      f"winner called {m['value_acc']:.1%}{tag}", flush=True)
    print(f"Done. Best held-out loss {best:.3f}; network saved to {out / 'net.pt'}")


if __name__ == "__main__":
    main()
