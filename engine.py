"""Fixed positive-state ODE and leakage-separated input construction."""
import os

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import time
import numpy as np
import torch
from scipy.optimize import minimize

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)


def center(x):
    return x - x.mean(-1, keepdims=True)


# Parameter order: mean growth, 68 deviations (centered in the RHS),
# saturation, coupling, native anchor correction, and a fixed zero.
def rhs(x, p, S):
    r = p[0] + p[1:69] - p[1:69].mean()
    network = S
    return x * r - p[69] * x * x + p[70] * (x @ network)


def flow(x, t, p, S, step=0.25):
    steps = max(1, int(np.ceil(float(t.detach().max()) / step)))
    h = t[:, None] / steps
    for _ in range(steps):
        k1 = rhs(x, p, S)
        k2 = rhs(x + h * k1 / 2, p, S)
        k3 = rhs(x + h * k2 / 2, p, S)
        k4 = rhs(x + h * k3, p, S)
        x = x + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    return x


def fit(D, ids, maxiter=300):
    started = time.perf_counter()
    x = torch.tensor(D["x0"][ids])
    dt = torch.tensor(D["dt"][ids])
    target = torch.tensor(D["last"][ids] - D["raw0"][ids])
    eps = torch.tensor(D["eps0"][ids])
    S = torch.tensor(D["S"])
    bounds = (
        [(-0.3, 0.3)] + [(-0.3, 0.3)] * 68 + [(0.02, 2.0), (0.0, 0.3), (0.0, 1.0), (0.0, 0.0)]
    )

    def objective(z):
        p = torch.tensor(z, requires_grad=True)
        pred = flow(x, dt, p, S) - x - p[71] * eps
        loss = ((pred - target) ** 2).mean() + 0.1 * ((p[1:69] - p[1:69].mean()) ** 2).mean()
        loss.backward()
        return float(loss.detach()), p.grad.detach().numpy()

    candidates = []
    for beta, theta in [(0.01, 0.0), (0.06, 0.0)]:
        p = np.r_[0.04, np.zeros(68), 0.15, beta, 0.1, theta]
        startval = objective(p)[0]
        result = minimize(
            objective,
            p,
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": maxiter, "ftol": 1e-10, "gtol": 1e-6, "maxls": 25},
        )
        if not np.isfinite(result.fun):
            raise ValueError("Nonfinite ODE optimization")
        if result.fun > startval:
            candidates.append((startval, p, False, "start retained", 0))
        candidates.append(
            (
                float(result.fun),
                result.x,
                bool(result.success),
                str(result.message),
                int(result.nit),
            )
        )
    loss, p, success, message, nit = min(candidates, key=lambda z: z[0])
    return p, dict(
        loss=loss,
        success=success,
        message=message,
        nit=nit,
        seconds=time.perf_counter() - started,
        a=p[0],
        q=p[69],
        beta=p[70],
        gamma=p[71],
        theta=p[72],
        starts=[dict(loss=c[0], success=c[2], nit=c[4]) for c in candidates],
    )


def predict_inputs(D, ids, p, step=0.25):
    """Never reads last PET. Both A and B output raw dynamic increments."""
    S = torch.tensor(D["S"])
    p = torch.tensor(p)
    x = torch.tensor(D["x0"][ids])
    dt = torch.tensor(D["dt"][ids])
    early = torch.tensor(D["early"][ids])
    with torch.no_grad():
        dynA = flow(x, dt, p, S, step) - x
        eulerA = dt[:, None] * rhs(x, p, S)
        earlypred = flow(x, early, p, S, step)
        q = (earlypred - x).mean(1)
        observed = torch.tensor((D["raw1"][ids] - D["raw0"][ids]).mean(1))
        lam = 0.08**2 / 0.7**2
        speed = torch.clamp((q * observed + lam) / (q * q + lam), 0, 3)
        init = 0.5 * torch.tensor(D["x1"][ids]) + 0.5 * flow(x, early * speed, p, S, step)
        future = torch.tensor(np.maximum(D["dt"][ids] - D["early"][ids], 0)) * speed
        dynB = flow(init, future, p, S, step) - init
        eulerB = future[:, None] * rhs(init, p, S)
    for z in [dynA, dynB, earlypred, init]:
        assert torch.isfinite(z).all()
    return dict(
        A=dynA.numpy(),
        B=dynB.numpy(),
        EulerA=eulerA.numpy(),
        EulerB=eulerB.numpy(),
        speed=speed.numpy(),
        initB=init.numpy(),
    )


def truth(D, ids, task):
    return D["last"][ids] - D["raw0" if task == "A" else "raw1"][ids]


def interval(D, ids, task):
    return D["dt"][ids] - (0 if task == "A" else D["early"][ids])
