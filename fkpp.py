"""Cohort-specific Local FKPP adaptation with empirical Bayes updating."""
import numpy as np
import torch
from scipy.optimize import minimize
from sklearn.mixture import GaussianMixture
import engine as e

STEP = 0.125


class LocalFKPP:
    def __init__(self, D, train):
        self.D = D
        self.regional = {}
        self.gmm = []
        for c in np.unique(D["cohort"]):
            tr = train[D["cohort"][train] == c]
            s0 = []
            cc = []
            for k in range(68):
                g = GaussianMixture(2, n_init=3, random_state=20261210, reg_covar=1e-4).fit(
                    D["raw0"][tr, k, None]
                )
                lo, hi = np.argsort(g.means_.ravel())
                b = g.means_[lo, 0]
                cap = g.means_[hi, 0] + 2.326347874 * g.covariances_[hi, 0, 0] ** 0.5
                s0.append(b)
                cc.append(cap)
                self.gmm.append(
                    dict(
                        cohort=c,
                        roi=D["roi_names"][k],
                        background=b,
                        capacity=cap,
                        high_weight=g.weights_[hi],
                        converged=bool(g.converged_),
                    )
                )
            self.regional[c] = (np.array(s0), np.array(cc))
        v = D["volumes"][train]
        v = v[np.isfinite(v).all(1)]
        v = (v / v.max(1, keepdims=True)).mean(0)
        self.v = v
        L = np.diag(D["S"].sum(1)) - D["S"]
        self.L = L
        val, Q = np.linalg.eigh(L / np.sqrt(v[:, None] * v[None, :]))
        self.ev = torch.tensor(np.maximum(val, 0))
        self.Q = torch.tensor(Q)
        self.sv = torch.tensor(np.sqrt(v))

    def states(self, ids, which):
        s0 = np.array([self.regional[c][0] for c in self.D["cohort"][ids]])
        cc = np.array([self.regional[c][1] for c in self.D["cohort"][ids]])
        return np.clip(self.D[which][ids], s0, cc) - s0, cc - s0, s0

    def flow(self, x, K, t, p, step=STEP):
        counts = torch.clamp(torch.ceil(t / step), min=1).to(torch.int64)
        n = int(counts.max())
        h = t[:, None] / counts[:, None]
        rho = p[:, 0, None]
        alpha = p[:, 1, None]
        attenuation = torch.exp(-rho * h * self.ev[None, :])
        factor = torch.exp(alpha * K * h / 2)

        def reaction(z):
            return z * factor / (1 + (z / K) * (factor - 1))

        for iteration in range(n):
            z = reaction(x)
            z = ((z * self.sv) @ self.Q * attenuation) @ self.Q.T / self.sv
            z = reaction(z)
            x = torch.where((counts > iteration)[:, None], z, x)
        return x

    def fit_params(self, ids, which, target, t, mu=None, var=None, sigma2=0.01, lam=1.0):
        x, K, s0 = self.states(ids, which)
        cc = s0 + K
        y = np.clip(target, s0, cc) - s0
        tx, tK, ty, tt = map(torch.tensor, (x, K, y, t))
        n = len(ids)
        prior_mu = np.zeros((n, 2)) if mu is None else mu
        prior_var = np.ones((n, 2)) if var is None else var
        pm, pv = torch.tensor(prior_mu), torch.tensor(prior_var)
        sv = torch.tensor(np.broadcast_to(sigma2, (n,)))

        def evaluate(values, subset=None):
            sel = np.arange(n) if subset is None else np.asarray(subset)
            p = torch.tensor(values, requires_grad=True)
            pred = self.flow(tx[sel], tK[sel], tt[sel], p)
            losses = ((pred - ty[sel]) ** 2).sum(1) / (2 * sv[sel]) + lam * 0.5 * (
                (p - pm[sel]) ** 2 / pv[sel]
            ).sum(1)
            losses.sum().backward()
            value = losses.detach().numpy()
            gradient = p.grad.detach().numpy()
            bad = (
                ~np.isfinite(value)
                | ~np.isfinite(gradient).all(1)
                | (pred.detach().numpy().min(1) < -1e-8)
            )
            value[bad] = 1e30
            gradient[bad] = 0
            return value, gradient

        starts = (
            [np.tile([0.01, 0.03], (n, 1)), np.tile([0.08, 0.15], (n, 1))]
            if mu is None
            else [mu.copy(), np.tile([0.01, 0.03], (n, 1))]
        )
        lower = np.array([0.0, -0.5])
        upper = np.array([0.3, 0.5])
        outputs = []
        logs = []
        for start in starts:
            p = np.clip(start, lower, upper)
            value, g = evaluate(p)
            done = np.zeros(n, bool)
            for iteration in range(100):
                active = ((p <= lower + 1e-10) & (g > 0)) | ((p >= upper - 1e-10) & (g < 0))
                pg = np.where(active, 0, g)
                done |= np.max(abs(pg), axis=1) < 1e-5
                if done.all():
                    break
                pending = np.where(~done)[0]
                H = np.tile(np.eye(2), (n, 1, 1))
                for j in range(2):
                    plus = p[pending].copy()
                    minus = p[pending].copy()
                    plus[:, j] = np.minimum(plus[:, j] + 1e-4, upper[j])
                    minus[:, j] = np.maximum(minus[:, j] - 1e-4, lower[j])
                    H[pending, :, j] = (
                        evaluate(plus, pending)[1] - evaluate(minus, pending)[1]
                    ) / (plus[:, j] - minus[:, j])[:, None]
                H = (H + H.transpose(0, 2, 1)) / 2
                ev, Q = np.linalg.eigh(H)
                H = (Q * np.maximum(ev, 1e-3)[:, None, :]) @ Q.transpose(0, 2, 1)
                for j in range(2):
                    mask = active[:, j]
                    H[mask, j, :] = 0
                    H[mask, :, j] = 0
                    H[mask, j, j] = 1
                direction = -np.linalg.solve(H, pg[:, :, None])[:, :, 0]
                ratio = np.maximum(np.max(abs(direction) / np.array([0.1, 0.2]), axis=1), 1)
                direction /= ratio[:, None]
                direction[done] = 0
                scale = np.ones(n)
                accepted = done.copy()
                candidate = p.copy()
                newvalue = value.copy()
                newg = g.copy()
                for _ in range(16):
                    pending = np.where(~accepted)[0]
                    trial = np.clip(
                        p[pending] + scale[pending, None] * direction[pending], lower, upper
                    )
                    vv, gg = evaluate(trial, pending)
                    good = vv <= value[pending] + 1e-4 * np.sum(
                        g[pending] * (trial - p[pending]), axis=1
                    )
                    take = pending[good]
                    candidate[take] = trial[good]
                    newvalue[take] = vv[good]
                    newg[take] = gg[good]
                    accepted[take] = True
                    if accepted.all():
                        break
                    scale[~accepted] *= 0.5
                small = (
                    (abs(newvalue - value) < 1e-10 * (1 + abs(value)))
                    & (np.max(abs(candidate - p), axis=1) < 1e-7)
                    & accepted
                )
                done |= small
                p, value, g = candidate, newvalue, newg
            # Resolve only unfinished two-parameter subjects with the independent reference optimizer.
            fallback = []
            for i in np.where(~done)[0]:

                def obj(v):
                    vv, gg = evaluate(v[None, :], [i])
                    return float(vv[0]), gg[0]

                r = minimize(
                    obj,
                    p[i],
                    jac=True,
                    method="L-BFGS-B",
                    bounds=list(zip(lower, upper)),
                    options={"maxiter": 300, "ftol": 1e-12, "gtol": 1e-6, "maxls": 40},
                )
                if r.fun <= value[i]:
                    p[i] = r.x
                    value[i] = r.fun
                done[i] = bool(r.success)
                fallback.append(
                    dict(subject=int(ids[i]), success=bool(r.success), nit=int(r.nit))
                )
            outputs.append((p.copy(), value.copy()))
            logs.append(
                dict(
                    success=bool(done.all()),
                    nit=iteration + 1,
                    loss=float(value.mean()),
                    message="independent batched 2D Newton with per-person L-BFGS fallback",
                    fallback=fallback,
                    n_success=int(done.sum()),
                    n_subjects=n,
                )
            )
        choose = outputs[1][1] < outputs[0][1]
        best = outputs[0][0].copy()
        best[choose] = outputs[1][0][choose]
        return best, logs

    def train(self, ids):
        p, logs = self.fit_params(ids, "raw0", self.D["last"][ids], self.D["dt"][ids])
        self.priors = {}
        x, K, s0 = self.states(ids, "raw0")
        with torch.no_grad():
            pred = self.flow(
                torch.tensor(x),
                torch.tensor(K),
                torch.tensor(self.D["dt"][ids]),
                torch.tensor(p),
            ).numpy()
        y = np.clip(self.D["last"][ids], s0, s0 + K) - s0
        for c in np.unique(self.D["cohort"]):
            mask = self.D["cohort"][ids] == c
            self.priors[c] = (
                p[mask].mean(0),
                np.maximum(p[mask].var(0, ddof=1), 1e-4),
                max(float(np.mean((pred[mask] - y[mask]) ** 2)), 1e-5),
            )
        return p, logs

    def predict(self, ids, task, lam=1.0):
        mu = np.array([self.priors[c][0] for c in self.D["cohort"][ids]])
        var = np.array([self.priors[c][1] for c in self.D["cohort"][ids]])
        sigma = np.array([self.priors[c][2] for c in self.D["cohort"][ids]])
        logs = []
        p = mu
        if task == "B":
            p, logs = self.fit_params(
                ids, "raw0", self.D["raw1"][ids], self.D["early"][ids], mu, var, sigma, lam
            )
        x, K, s0 = self.states(ids, "raw0" if task == "A" else "raw1")
        t = e.interval(self.D, ids, task)
        with torch.no_grad():
            z = self.flow(
                torch.tensor(x), torch.tensor(K), torch.tensor(t), torch.tensor(p)
            ).numpy()
        out = s0 + z - self.D["raw0" if task == "A" else "raw1"][ids]
        if not np.isfinite(out).all():
            raise ValueError("Nonfinite prediction")
        return out, p, logs
