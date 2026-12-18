"""Forecast cortical tau-PET change from one or two scans."""
from pathlib import Path
import argparse
import json
import engine as e
import numpy as np
import readout as ro
from scores import summarize

ROOT = Path(__file__).resolve().parent


def load(path):
    labels = (ROOT / "connectome/regions.txt").read_text(encoding="utf-8").splitlines()
    if path is None:
        from data_prep.synthetic import make_demo

        D = make_demo(labels)
    else:
        with np.load(path, allow_pickle=False) as z:
            D = dict(z)
    if list(D["roi_names"]) != labels:
        raise ValueError("Region order must match connectome/regions.txt")
    D["S"] = np.loadtxt(ROOT / "connectome/S.csv", delimiter=",")
    ref = [
        i
        for i, l in enumerate(labels)
        if l.endswith(("_PERICALCARINE", "_PRECENTRAL", "_POSTCENTRAL"))
    ]
    D["offset"] = np.median((D["raw0"] - D["s0"])[:, ref], axis=1)
    for t in ("0", "1"):
        c = D["raw" + t] - D["s0"] - D["offset"][:, None]
        D["x" + t] = np.maximum(c, 0)
        D["eps" + t] = e.center(c - D["x" + t])
    return D


def partitions(tr, te, inner):
    for k in range(3):
        yield k, tr[inner[tr] != k], tr[inner[tr] == k]
    yield -1, tr, te


def rate_predictions(D, tr, te, inner, seed, records):
    # Form the provisional second-scan state out of fold for the rate comparator.
    R = ro.rate_data(D, D["x0"], "A")
    projected = np.zeros_like(D["x0"])
    for k, it, iv in partitions(tr, te, inner):
        delta = ro.rate_fit(R, D, it, iv, "A", seed, records if k == -1 else [])
        projected[iv] = D["x0"][iv] + delta / D["dt"][iv, None] * D["early"][iv, None]
    fused = 0.5 * D["x1"] + 0.5 * np.maximum(projected, 0)
    btr = tr[D["hasB"][tr]]
    bte = te[D["hasB"][te]]
    b = ro.rate_fit(ro.rate_data(D, fused, "B"), D, btr, bte, "B", seed, records)
    return {"A": delta, "B": b}


def common_map(D, ids, task):
    h = e.interval(D, ids, task)
    return (h[:, None] * e.center(e.truth(D, ids, task))).sum(0) / (h @ h)


def dynamics(D, tr, te, inner, name, records):
    # Conservative reaction-diffusion replaces the network operator only.
    if name == "RD":
        D = dict(D, S=D["S"] - np.diag(D["S"].sum(1)))
    F = {t: np.zeros_like(D["x0"]) for t in ["A", "B", "EulerA", "EulerB"]}
    for k, it, iv in partitions(tr, te, inner):
        p, log = e.fit(D, it)
        records.append(dict(model=name, inner=k, parameters=p.tolist(), **log))
        values = e.predict_inputs(D, iv, p)
        for key in F:
            F[key][iv] = values[key]
        print(name, "fit", k, log["message"], flush=True)
    out = {}
    for task in ["A", "B"]:
        who, cal = ro.calibrate(D, F[task], tr, te, inner, task, name, records)
        dyn = F[task][who]
        mean = dyn.mean(1, keepdims=True)
        eps = D["eps0" if task == "A" else "eps1"][who]
        native = dyn - p[71] * eps
        forecast = mean + e.center(cal)
        np.testing.assert_allclose(forecast.mean(1), native.mean(1), rtol=0, atol=1e-12)
        out[task] = {name + "_native": native, name: forecast}
        if name == "U":
            # Matched cortical mean for the common-map comparator.
            train = tr if task == "A" else tr[D["hasB"][tr]]
            h = e.interval(D, who, task)[:, None]
            out[task]["common_map"] = mean + h * common_map(D, train, task)
            out[task]["U_both_calibrated"] = cal
            _, euler = ro.calibrate(D, F["Euler" + task], tr, te, inner, task, "Euler", records)
            out[task]["Euler_both_calibrated"] = euler
    return out


def local_fkpp(D, tr, te, inner, records):
    from fkpp import LocalFKPP

    if "volumes" not in D or not np.isfinite(D["volumes"][tr]).all(axis=1).any():
        raise ValueError("Local FKPP requires regional volumes in training data")
    FA = np.zeros_like(D["x0"])
    FB = {l: np.zeros_like(FA) for l in ro.GRID}
    bt = tr[D["hasB"][tr]]
    be = te[D["hasB"][te]]
    for k, it, iv in partitions(tr, te, inner):
        model = LocalFKPP(D, it)
        model.train(it)
        FA[iv] = model.predict(iv, "A")[0]
        if k != -1:
            biv = iv[D["hasB"][iv]]
            for lam in ro.GRID:
                FB[lam][biv] = model.predict(biv, "B", lam)[0]
        print("Local FKPP fit", k, flush=True)
    scores = [np.mean((FB[lam][bt] - e.truth(D, bt, "B")) ** 2) for lam in ro.GRID]
    lam = ro.GRID[int(np.argmin(scores))]
    F = FB[lam]
    F[be] = model.predict(be, "B", lam)[0]
    records.append(dict(model="LocalFKPP", B_lambda=lam, inner_mse=scores))
    out = {}
    for task, features in [("A", FA), ("B", F)]:
        who, p = ro.calibrate(D, features, tr, te, inner, task, "LocalFKPP", records)
        out[task] = {"LocalFKPP_native": features[who], "LocalFKPP_both_calibrated": p}
    return out


def forecast(D, tr, te, fold, extra):
    """Blind all non-training endpoints before fitting and forecasting."""
    last = np.full_like(D["last"], np.nan)
    last[tr] = D["last"][tr]
    D = dict(D, last=last)
    seed = 20261211 + fold
    inner = ro.folds(tr, D["cohort"], 3, seed)
    records = []
    rates = rate_predictions(D, tr, te, inner, seed, records)
    preds = dynamics(D, tr, te, inner, "U", records)
    for t in ("A", "B"):
        preds[t].update(rate=rates[t], no_change=np.zeros_like(rates[t]))
    for model in extra:
        if model == "rd":
            additional = dynamics(D, tr, te, inner, "RD", records)
        elif model == "fkpp":
            additional = local_fkpp(D, tr, te, inner, records)
        elif model == "neural":
            import neural

            additional = neural.compare(D, tr, te, inner, fold, records)
        for t in ("A", "B"):
            preds[t].update(additional[t])
    return preds, records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    inputs = p.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--demo", action="store_true", help="Use synthetic scans")
    inputs.add_argument(
        "--data", type=Path, help="Private .npz prepared by data_prep/prepare.py"
    )
    p.add_argument("--mode", choices=["test", "cv"], default="test")
    p.add_argument("--extra", nargs="+", choices=["rd", "fkpp", "neural"], default=[])
    p.add_argument("--output", type=Path, default=Path("results"))
    args = p.parse_args()
    D = load(args.data)
    out = args.output / ("demo" if args.demo else "private") / args.mode
    out.mkdir(parents=True, exist_ok=True)
    train = np.flatnonzero(D["split"] == "train")
    blocks = {"A": [], "B": []}
    for fold in range(5) if args.mode == "cv" else [0]:
        if args.mode == "cv":
            tr = train[D["outer_fold"][train] != fold]
            te = train[D["outer_fold"][train] == fold]
        else:
            tr = train
            te = np.flatnonzero(D["split"] == "test")
        print("Fold", fold, "train", len(tr), "evaluate", len(te), flush=True)
        preds, records = forecast(D, tr, te, fold, args.extra)
        (out / f"fit_{fold}.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
        for t in blocks:
            who = te if t == "A" else te[D["hasB"][te]]
            blocks[t].append((who, fold, preds[t]))
    summarize(D, blocks, out)
    print("Saved", out)


if __name__ == "__main__":
    main()
