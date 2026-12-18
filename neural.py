"""Matched residual graph and node-wise neural baselines."""
import numpy as np
import torch
from torch import nn
import engine as e

WD = [0.0001, 0.01, 1.0]
EPOCHS = [10, 25, 50, 100, 200]


def features(D, task):
    x = D["x0" if task == "A" else "x1"]
    raw = D["raw0" if task == "A" else "raw1"]
    eps = D["eps0" if task == "A" else "eps1"]
    dt = e.interval(D, np.arange(len(x)), task)
    tile = lambda z: np.broadcast_to(z[:, None], x.shape)
    channels = [
        x,
        x * x,
        raw,
        eps,
        tile(D["offset"]),
        tile(x.mean(1)),
        tile((x * x).mean(1)),
        tile(dt),
    ]
    if task == "B":
        speed = (D["raw1"] - D["raw0"]) / D["early"][:, None]
        channels += [D["x0"], speed, tile(speed.mean(1))]
    return np.stack(channels, -1), dt


def graph(S):
    W = S + np.eye(len(S))
    d = np.sqrt(W.sum(1))
    return W / d[:, None] / d[None, :]


class Net(nn.Module):
    def __init__(self, nfeat, G):
        super().__init__()
        self.register_buffer("G", torch.tensor(G, dtype=torch.float32))
        self.roi = nn.Embedding(68, 8)
        self.input = nn.Linear(nfeat + 8, 16)
        self.local = nn.Linear(16, 16)
        self.message = nn.Linear(16, 16, bias=False)
        self.out = nn.Linear(16, 1)
        # A small initial rate avoids unstable large increments, without freezing a zero branch.
        with torch.no_grad():
            self.out.weight.mul_(0.01)
            self.out.bias.zero_()

    def forward(self, X, dt):
        identity = self.roi.weight[None].expand(len(X), -1, -1)
        h = torch.tanh(self.input(torch.cat([X, identity], -1)))
        h = h + torch.tanh(self.local(h) + self.message(torch.einsum("ij,bjh->bih", self.G, h)))
        return dt[:, None] * self.out(h).squeeze(-1)


def prepare(X, tr, ids):
    mu = X[tr].mean((0, 1))
    sd = X[tr].std((0, 1))
    sd = np.where(sd > 1e-8, sd, 1.0)
    return torch.tensor((X[ids] - mu) / sd, dtype=torch.float32), mu, sd


def fit(X, dt, y, tr, va, G, wd, epochs, seed, save=None):
    torch.manual_seed(seed)
    tx, mu, sd = prepare(X, tr, tr)
    vx = torch.tensor((X[va] - mu) / sd, dtype=torch.float32)
    tt = torch.tensor(dt[tr], dtype=torch.float32)
    vt = torch.tensor(dt[va], dtype=torch.float32)
    ty = torch.tensor(y[tr], dtype=torch.float32)
    net = Net(X.shape[-1], G)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=wd)
    values = {}
    for epoch in range(1, max(epochs) + 1):
        net.train()
        opt.zero_grad()
        pred = net(tx, tt)
        loss = ((pred - ty) ** 2).mean()
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite neural training loss")
        loss.backward()
        opt.step()
        if epoch in epochs:
            net.eval()
            with torch.no_grad():
                vp = net(vx, vt).numpy()
                tp = net(tx, tt).numpy()
            er = tp - y[tr]
            values[epoch] = (
                vp,
                dict(
                    train_mse=float((er * er).mean()),
                    train_spatial_mse=float((e.center(er) ** 2).mean()),
                ),
            )
    if save is not None:
        torch.save(
            dict(
                state_dict=net.state_dict(),
                mu=mu,
                sd=sd,
                nfeat=X.shape[-1],
                epoch=max(epochs),
                wd=wd,
                seed=seed,
            ),
            save,
        )
    return values, sum(p.numel() for p in net.parameters())


def compare(D, tr, te, inner, fold, records):
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float32)
        return _compare(D, tr, te, inner, fold, records)
    finally:
        torch.set_default_dtype(previous)


def _compare(D, tr, te, inner, fold, records):
    ids = np.arange(len(D["keys"]))
    preds = {"A": {}, "B": {}}
    for task in ["A", "B"]:
        X, dt = features(D, task)
        y = e.truth(D, ids, task)
        tt = tr if task == "A" else tr[D["hasB"][tr]]
        tv = te if task == "A" else te[D["hasB"][te]]
        for name, G in [("MLP", np.eye(68)), ("Residual_GNN", graph(D["S"]))]:
            scores = np.zeros((len(WD), len(EPOCHS)))
            for k in range(3):
                it = tt[inner[tt] != k]
                iv = tt[inner[tt] == k]
                for j, wd in enumerate(WD):
                    vals, _ = fit(X, dt, y, it, iv, G, wd, EPOCHS, 20261210 + 100 * fold + k)
                    for q, ep in enumerate(EPOCHS):
                        scores[j, q] += len(iv) * np.mean((vals[ep][0] - y[iv]) ** 2)
            scores /= len(tt)
            j, q = np.unravel_index(scores.argmin(), scores.shape)
            wd = WD[j]
            ep = EPOCHS[q]
            vals, _ = fit(X, dt, y, tt, tv, G, wd, [ep], 20261210 + 100 * fold + 99)
            preds[task][name] = vals[ep][0]
            records.append(
                dict(task=task, model=name, wd=wd, epoch=ep, inner_mse=scores.tolist())
            )
    return preds
