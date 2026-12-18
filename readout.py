"""Three-fold tuning of the regional readout and two-scale rate comparator."""
import numpy as np
import engine as e
from engine import center


def folds(ids, cohort, n, seed):
    out = np.zeros(len(cohort), int)
    rng = np.random.default_rng(seed)
    for c in sorted(set(cohort[ids])):
        group = ids[cohort[ids] == c]
        for k, part in enumerate(np.array_split(rng.permutation(group), n)):
            out[part] = k
    return out


GRID = [1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0]


def matrices(D, tr, te, part):
    def make(ix):
        x = D["clean"][ix]
        y = D["base"][ix]
        sym = D["sym"][ix]
        if part == "global":
            return np.column_stack([x.mean(1), (x * x).mean(1), sym.mean(1), D["offset"][ix]])
        c = [center(v) for v in [x, x * x, sym, y]]
        return np.stack(c, -1).reshape(-1, len(c))

    a, b = make(tr), make(te)
    # Spatial features must keep exact zero within-person means: scale without translation.
    mu = np.zeros(a.shape[1]) if part == "spatial" else a.mean(0)
    sd = a.std(0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    a = (a - mu) / sd
    b = (b - mu) / sd
    p = a.shape[1]
    if part == "spatial":
        Q = np.eye(68) - np.ones((68, 68)) / 68
        X = np.column_stack([a, np.tile(Q, (len(tr), 1))])
        Z = np.column_stack([b, np.tile(Q, (len(te), 1))])
        slope = np.arange(p)
        roi = np.arange(p, p + 68)
        target = center(D["rate"][tr]).ravel()
        w = np.repeat(D["dt"][tr] ** 2, 68)
    elif part == "global":
        X = np.column_stack([np.ones(len(a)), a])
        Z = np.column_stack([np.ones(len(b)), b])
        slope = np.arange(1, p + 1)
        roi = np.array([], int)
        target = D["rate"][tr].mean(1)
        w = D["dt"][tr] ** 2
    return X, Z, target, w, slope, roi


def target(D, ix, part):
    if part == "global":
        return D["delta"][ix].mean(1)
    if part == "spatial":
        return center(D["delta"][ix]).ravel()
    return D["delta"][ix].ravel()


def endpoint(rate, D, ix, part):
    return rate * (D["dt"][ix] if part == "global" else np.repeat(D["dt"][ix], 68))


def design_read(D, F, tr, te, task, part):
    def make(ids):
        dt = e.interval(D, ids, task)
        if part == "global":
            return np.column_stack([dt, F[ids].mean(1)])
        eps = D["eps0" if task == "A" else "eps1"][ids]
        return np.stack([e.center(F[ids]), -eps], axis=-1).reshape(-1, 2)

    X, Z = make(tr), make(te)
    scale = X.std(0)
    scale = np.where(scale > 1e-12, scale, 1)
    if part == "global":
        scale[0] = 1
        X = X / scale
        Z = Z / scale
        si = np.array([1])
        ri = np.array([], int)
        bound = None
        y = e.truth(D, tr, task).mean(1)
    else:
        X = X / scale
        Z = Z / scale
        Q = np.eye(68) - np.ones((68, 68)) / 68
        X = np.column_stack(
            [X, np.repeat(e.interval(D, tr, task), 68)[:, None] * np.tile(Q, (len(tr), 1))]
        )
        Z = np.column_stack(
            [Z, np.repeat(e.interval(D, te, task), 68)[:, None] * np.tile(Q, (len(te), 1))]
        )
        si = np.array([0, 1])
        ri = np.arange(2, 70)
        bound = (1, scale[1])
        y = e.center(e.truth(D, tr, task)).ravel()
    return X.T @ X / len(y), X.T @ y / len(y), Z, si, ri, bound


def solve(P, l, r):
    G, rhs, Z, si, ri, bound = P
    G = G.copy()
    G[si, si] += l
    G[ri, ri] += r
    coef = np.linalg.lstsq(G, rhs, rcond=None)[0]
    if bound is not None:
        k, upper = bound
        if coef[k] < 0 or coef[k] > upper:
            value = np.clip(coef[k], 0, upper)
            keep = np.arange(len(coef)) != k
            coef[keep] = np.linalg.lstsq(
                G[np.ix_(keep, keep)], rhs[keep] - G[keep, k] * value, rcond=None
            )[0]
            coef[k] = value
    return Z @ coef, coef


# F holds cross-fitted dynamic increments for tr and full-training forecasts for te.
def calibrate(D, F, tr, te, inner, task, name, records):
    if task == "B":
        tr = tr[D["hasB"][tr]]
        te = te[D["hasB"][te]]
    pred = np.zeros((len(te), 68))
    for part in ["global", "spatial"]:
        candidates = (
            [(l, 0.0) for l in GRID]
            if part == "global"
            else [(l, r) for l in GRID for r in GRID]
        )
        scores = np.zeros(len(candidates))
        for k in range(3):
            it = tr[inner[tr] != k]
            iv = tr[inner[tr] == k]
            P = design_read(D, F, it, iv, task, part)
            truth = e.truth(D, iv, task)
            truth = truth.mean(1) if part == "global" else e.center(truth).ravel()
            for j, (l, r) in enumerate(candidates):
                scores[j] += len(iv) * np.mean((solve(P, l, r)[0] - truth) ** 2)
        scores /= len(tr)
        l, r = candidates[int(np.argmin(scores))]
        P = design_read(D, F, tr, te, task, part)
        value, coef = solve(P, l, r)
        pred += value[:, None] if part == "global" else value.reshape(-1, 68)
        records.append(
            dict(
                model=name,
                task=task,
                part=part,
                l2=l,
                roi_l2=r,
                inner_mse=float(scores.min()),
                coefficients=coef.tolist(),
            )
        )
        if part == "spatial":
            eps = D["eps0" if task == "A" else "eps1"][tr]
            sd = np.array([e.center(F[tr]).ravel().std(), eps.ravel().std()])
            kappa, eta = coef[:2] / np.where(sd > 1e-12, sd, 1.0)
            records[-1].update(kappa=kappa, eta=eta, b=e.center(coef[2:]).tolist())
    return te, pred


def rate_data(D, x, task):
    dt = e.interval(D, np.arange(len(D["keys"])), task)
    target = e.truth(D, np.arange(len(D["keys"])), task)
    return dict(
        clean=x,
        base=D["raw0" if task == "A" else "raw1"],
        offset=D["offset"],
        sym=x @ D["S"],
        dt=dt,
        delta=target,
        rate=target / np.maximum(dt[:, None], 1e-12),
        early_slope=(D["raw1"] - D["raw0"]).mean(1) / D["early"],
    )


def rate_design(R, tr, te, part, task):
    X, Z, y, w, si, ri = matrices(R, tr, te, part)
    if task == "B" and part == "global":
        a = R["early_slope"][tr]
        b = R["early_slope"][te]
        sd = max(a.std(), 1e-12)
        X = np.column_stack([X, (a - a.mean()) / sd])
        Z = np.column_stack([Z, (b - a.mean()) / sd])
        si = np.r_[si, X.shape[1] - 1]
    return X.T @ (X * w[:, None]) / len(y), X.T @ (y * w) / len(y), Z, si, ri, None


def rate_fit(R, D, tr, te, task, seed, records):
    inner = folds(tr, D["cohort"], 3, seed)
    pred = np.zeros((len(te), 68))
    for part in ["global", "spatial"]:
        candidates = (
            [(l, 0.0) for l in GRID]
            if part == "global"
            else [(l, r) for l in GRID for r in GRID]
        )
        scores = np.zeros(len(candidates))
        for k in range(3):
            it = tr[inner[tr] != k]
            iv = tr[inner[tr] == k]
            P = rate_design(R, it, iv, part, task)
            truth = target(R, iv, part)
            for j, (l, r) in enumerate(candidates):
                scores[j] += len(iv) * np.mean(
                    (endpoint(solve(P, l, r)[0], R, iv, part) - truth) ** 2
                )
        scores /= len(tr)
        l, r = candidates[int(np.argmin(scores))]
        value = endpoint(solve(rate_design(R, tr, te, part, task), l, r)[0], R, te, part)
        pred += value[:, None] if part == "global" else value.reshape(-1, 68)
        records.append(dict(model="Step2_rate", task=task, part=part, l2=l, roi_l2=r))
    return pred
