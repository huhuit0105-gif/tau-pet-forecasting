"""Participant-weighted errors, paired contrasts and fixed-forecast intervals."""
import csv
import numpy as np
import engine as e


def metrics(y, p):
    err = p - y
    spatial = e.center(err)
    yp, pp = e.center(y), e.center(p)
    denom = np.linalg.norm(yp, axis=1) * np.linalg.norm(pp, axis=1)
    r = np.divide((yp * pp).sum(1), denom, out=np.full(len(y), np.nan), where=denom > 0)
    total = (err**2).mean(1)
    global_mse = err.mean(1) ** 2
    space = (spatial**2).mean(1)
    np.testing.assert_allclose(total, global_mse + space, rtol=1e-12, atol=1e-14)
    return dict(total_mse=total, global_mse=global_mse, spatial_mse=space, spatial_r=r)


def between_person(y, p, h, groups):
    # Remove each cohort/fold's shared annual residual pattern, in SUVR units.
    err = e.center(p - y)
    for g in groups:
        annual = h[g] @ err[g] / (h[g] @ h[g])
        err[g] -= h[g, None] * annual
    return np.mean(err**2)


def save(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def summarize(D, blocks, out):
    summary, paired, regions = [], [], []
    rng = np.random.default_rng(20261211)
    for t, parts in blocks.items():
        ids = np.concatenate([idx for idx, _, _ in parts])
        fold = np.concatenate([np.full(len(idx), k) for idx, k, _ in parts])
        group = [(str(c), int(f)) for c, f in zip(D["cohort"][ids], fold)]
        groups = [
            np.array([i for i, v in enumerate(group) if v == key]) for key in sorted(set(group))
        ]
        boot = np.concatenate(
            [rng.choice(g, (2000, len(g)), replace=True) for g in groups], axis=1
        )
        predictions = {m: np.concatenate([p[m] for _, _, p in parts]) for m in parts[0][2]}
        y = e.truth(D, ids, t)
        h = e.interval(D, ids, t)
        scores = {}
        for name, p in predictions.items():
            if not np.isfinite(p).all():
                raise ValueError(f"Nonfinite prediction in {name}")
            vals = metrics(y, p)
            scores[name] = vals
            means = {m: np.nanmean(a) if np.isfinite(a).any() else "" for m, a in vals.items()}
            summary.append(
                dict(
                    task=t,
                    model=name,
                    n=len(ids),
                    **means,
                    median_total_mse=np.median(vals["total_mse"]),
                    between_person_mse=between_person(y, p, h, groups),
                )
            )
            if name in ["U", "U_native", "rate", "common_map"]:
                print(
                    t,
                    name,
                    len(ids),
                    "total",
                    round(means["total_mse"], 7),
                    "spatial",
                    round(means["spatial_mse"], 7),
                )
        for name, p in [("observed", y), *predictions.items()]:
            for label, value in zip(D["roi_names"], e.center(p).mean(0)):
                regions.append(
                    dict(task=t, model=name, region=label, mean_centered_change=value)
                )
        pairs = [("U", ref) for ref in scores if ref != "U"]
        for method, ref in [
            ("RD", "RD_native"),
            ("LocalFKPP_both_calibrated", "LocalFKPP_native"),
        ]:
            if method in scores:
                pairs.append((method, ref))
        for method, ref in pairs:
            for metric, a in scores[method].items():
                d = a - scores[ref][metric]
                if metric != "spatial_r":
                    d = -d
                if not np.isfinite(d).all():
                    continue
                draws = d[boot]
                lo, hi = np.quantile(draws.mean(1), [0.025, 0.975])
                ml, mh = np.quantile(np.median(draws, axis=1), [0.025, 0.975])
                paired.append(
                    dict(
                        task=t,
                        model=method,
                        reference=ref,
                        metric=metric,
                        n=len(d),
                        wins=int((d > 0).sum()),
                        mean_gain=d.mean(),
                        low=lo,
                        high=hi,
                        median_gain=np.median(d),
                        median_low=ml,
                        median_high=mh,
                    )
                )
    save(out / "summary.csv", summary)
    save(out / "paired.csv", paired)
    save(out / "regional.csv", regions)
