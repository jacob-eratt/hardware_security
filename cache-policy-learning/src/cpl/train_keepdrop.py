"""Learned keep/drop model of the Tiger Lake L3 follower sets (RESULTS 12-05 section 17).

On this chip the L3 decides at each L2 castout whether to store the line (keep) or not (drop); for
follower sets that depends on a hidden global mode driven by leader-set traffic. This model reads a
program step by step (inputs: measure/experiments/tl_keepdrop_dataset.py FEATS) and outputs, at every
step, P(keep) for a line cast out of the L2 at that step, separately for the three line types
(0 new fetch, 1 L3 hit, 2 reused in the L2). The loss uses the labelled castouts only.

    python -m cpl.train_keepdrop --data-dir D --test-dir DT --run-dir runs/X [--epochs 20] [--hidden 64]
        [--layers 1] [--feats 0,1,2,...] [--batch-size 32] [--lr 2e-3]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

TYPES = ("new", "L3hit", "L2reuse")


def load(ddir, feats=None):
    D = dict(np.load(Path(ddir) / "data.npz"))
    meta = json.loads((Path(ddir) / "meta.json").read_text())
    X = D["X"].copy()
    for c in meta["count_cols"]:
        X[..., c] = np.log1p(X[..., c]) / 4
    if feats is not None:
        X = X[..., feats]
    D["Xn"] = X
    return D, meta


class KeepDropGRU(nn.Module):
    def __init__(self, n_in, hidden=64, layers=1):
        super().__init__()
        self.inp = nn.Linear(n_in, hidden)
        self.gru = nn.GRU(hidden, hidden, layers, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, len(TYPES)))

    def forward(self, x):                                  # x [B, T, F] -> logits [B, T, 3]
        h, _ = self.gru(torch.relu(self.inp(x)))
        return self.head(h)


def batch_logits(model, D, idx):
    x = torch.from_numpy(D["Xn"][idx])
    yt = torch.from_numpy(D["ytype"][idx].astype(np.int64))
    lg = model(x)
    return lg.gather(-1, yt.clamp(min=0)[..., None]).squeeze(-1)    # logit of the tested line type


@torch.no_grad()
def evaluate(model, D, idx, bs=64):
    model.eval()
    ok = np.zeros(len(TYPES)); n = np.zeros(len(TYPES)); okr = 0; nr = 0; rep_agree = 0
    for s in range(0, len(idx), bs):
        j = idx[s:s + bs]
        p = (batch_logits(model, D, j) > 0).numpy()
        y, yt, yr = D["y"][j], D["ytype"][j], D["y_rep"][j]
        lab = y >= 0
        for t in range(len(TYPES)):
            m = lab & (yt == t)
            ok[t] += (p[m] == (y[m] == 1)).sum(); n[t] += m.sum()
        m = lab & (yr >= 0)
        okr += (p[m] == (y[m] == 1)).sum(); nr += m.sum(); rep_agree += (y[m] == yr[m]).sum()
    model.train()
    out = {"acc": float(ok.sum() / max(n.sum(), 1)), "n": int(n.sum())}
    out.update({f"acc_{nm}": float(ok[t] / n[t]) if n[t] else float("nan") for t, nm in enumerate(TYPES)})
    if nr:
        out.update({"acc_on_repeated": float(okr / nr), "ceiling_run_to_run": float(rep_agree / nr), "n_repeated": int(nr)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--test-dir")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--feats", help="comma-separated input columns (default: all)")
    ap.add_argument("--max-train", type=int, default=0, help="use only the first N training programs (smoke tests)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    feats = [int(v) for v in a.feats.split(",")] if a.feats else None
    D, meta = load(a.data_dir, feats)
    tr = np.where(D["split"] == "train")[0]; va = np.where(D["split"] == "val")[0]
    if a.max_train:
        tr = tr[:a.max_train]; va = va[:max(8, a.max_train // 10)]
    run = Path(a.run_dir); run.mkdir(parents=True, exist_ok=True)
    model = KeepDropGRU(D["Xn"].shape[-1], a.hidden, a.layers)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    nparam = sum(p.numel() for p in model.parameters())
    print(f"[keepdrop] params={nparam:,} train={len(tr)} val={len(va)} feats={meta['feats'] if feats is None else [meta['feats'][i] for i in feats]}", flush=True)
    best = {"acc": -1}
    for ep in range(a.epochs):
        t0 = time.time(); tot = 0.0; nb = 0
        perm = tr[rng.permutation(len(tr))]
        for s in range(0, len(perm), a.batch_size):
            j = perm[s:s + a.batch_size]
            lg = batch_logits(model, D, j)
            y = torch.from_numpy(D["y"][j].astype(np.float32))
            m = y >= 0
            loss = nn.functional.binary_cross_entropy_with_logits(lg[m], y[m])
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            tot += float(loss.detach()); nb += 1
        ev = evaluate(model, D, va)
        print(f"[ep {ep:2d}] loss={tot / max(nb, 1):.4f} val_acc={ev['acc']:.4f} "
              + " ".join(f"{nm}={ev[f'acc_{nm}']:.4f}" for nm in TYPES) + f" ({time.time() - t0:.0f}s)", flush=True)
        torch.save({"model": model.state_dict(), "args": vars(a), "n_in": D["Xn"].shape[-1]}, run / "last.pt")
        if ev["acc"] > best["acc"]:
            best = dict(ev, epoch=ep)
            torch.save({"model": model.state_dict(), "args": vars(a), "n_in": D["Xn"].shape[-1]}, run / "best.pt")
    summary = {"best_val": best}
    if a.test_dir:
        model.load_state_dict(torch.load(run / "best.pt", weights_only=False)["model"])
        T, _ = load(a.test_dir, feats)
        te = evaluate(model, T, np.arange(len(T["y"])))
        summary["test"] = te
        print(f"[TEST] acc={te['acc']:.4f} " + " ".join(f"{nm}={te[f'acc_{nm}']:.4f}" for nm in TYPES)
              + (f"  on repeated labels {te['acc_on_repeated']:.4f} vs run-to-run {te['ceiling_run_to_run']:.4f}"
                 if "ceiling_run_to_run" in te else ""), flush=True)
    (run / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[done] best val {best['acc']:.4f} (epoch {best['epoch']}) -> {run / 'summary.json'}")


if __name__ == "__main__":
    main()
