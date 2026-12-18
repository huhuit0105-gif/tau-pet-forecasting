"""Build the private, participant-level forecasting archive from local DK68 tables."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


REGIONS = Path(__file__).resolve().parents[1] / "connectome" / "regions.txt"
PERSON = ["cohort", "participant"]


def read_regions(path):
    labels = Path(path).read_text(encoding="utf-8-sig").splitlines()
    if len(labels) != 68 or len(set(labels)) != 68:
        raise ValueError("Expected 68 distinct region names")
    return labels


def read_table(path):
    df = pd.read_csv(path, dtype={"participant": str}, float_precision="round_trip")
    if df[PERSON].isna().any().any() or not df.cohort.isin(["ADNI", "A4"]).all():
        raise ValueError(f"Check cohort and participant in {path.name}")
    return df


def outer_folds(cohort, split):
    rng = np.random.default_rng(20261210)
    fold = np.full(len(split), -1, dtype=int)
    for name in sorted(set(cohort)):
        idx = np.flatnonzero((cohort == name) & (split == "train"))
        for number, part in enumerate(np.array_split(rng.permutation(idx), 5)):
            fold[part] = number
    return fold


def prepare(data, labels):
    scans = read_table(data / "scans.csv")
    ref = read_table(data / "reference.csv")
    roles = read_table(data / "split.csv")
    if roles.duplicated(PERSON).any() or ref.duplicated(PERSON).any():
        raise ValueError(
            "Expected one row per participant in split and reference tables"
        )
    if not roles.split.isin(["train", "test", "prototype", "singleton"]).all():
        raise ValueError("Unknown participant assignment")
    if len(scans[PERSON].merge(ref[PERSON], on=PERSON)):
        raise ValueError("Reference and forecasting participants overlap")
    if not np.isfinite(ref[labels].to_numpy(float)).all():
        raise ValueError("Incomplete reference data")
    scans["day"] = pd.to_numeric(scans.day)
    if scans.duplicated(PERSON + ["day"]).any() or not np.isfinite(scans.day).all():
        raise ValueError(
            "Expected one complete scan per participant and acquisition day"
        )
    scans = scans.merge(roles, on=PERSON, how="outer", validate="many_to_one")
    if scans[["day", "split"]].isna().any().any():
        raise ValueError("Participant lists differ in scans and split files")

    # Keep the original within-split ordering for subject-wise fold assignment.
    scans = scans.loc[scans.split.isin(["train", "test"])].copy()
    scans["key"] = scans.cohort + ":" + scans.participant
    scans = scans.sort_values(["key", "day"])
    groups = scans.groupby("key", sort=False)
    scans["n"] = groups.day.transform("size")
    scans["visit"] = groups.cumcount()
    scans = scans.loc[scans.n.ge(2)]
    first = scans.loc[scans.visit.eq(0)].sort_values(
        ["split", "key"], ascending=[False, True]
    )
    if first.empty:
        raise ValueError("No longitudinal participants")
    second = scans.loc[scans.visit.eq(1)].set_index("key").loc[first.key]
    final = scans.loc[scans.visit.eq(scans.n - 1)].set_index("key").loc[first.key]
    split = first.split.to_numpy(str)
    cohort = first.cohort.to_numpy(str)
    has_b = first.n.to_numpy() >= 3
    raw0 = first[labels].to_numpy(float)
    t0 = first.day.to_numpy(float)
    means = ref.groupby("cohort")[labels].mean()
    packet = dict(
        keys=first.key.to_numpy(str),
        cohort=cohort,
        split=split,
        outer_fold=outer_folds(cohort, split),
        roi_names=np.asarray(labels, dtype=str),
        raw0=raw0,
        raw1=np.where(has_b[:, None], second[labels].to_numpy(float), raw0),
        last=final[labels].to_numpy(float),
        s0=means.loc[cohort].to_numpy(float),
        dt=(final.day.to_numpy(float) - t0) / 365.25,
        hasB=has_b,
        early=np.where(has_b, (second.day.to_numpy(float) - t0) / 365.25, 1.0),
    )
    if not np.isfinite(scans[labels].to_numpy(float)).all():
        raise ValueError("Only complete scans may enter the forecasting table")

    # The optional Local FKPP baseline uses first-scan volumes from training ADNI only.
    if (data / "volumes.csv").exists():
        volumes = read_table(data / "volumes.csv").set_index(PERSON)
        idx = (split == "train") & (cohort == "ADNI")
        v = volumes.loc[
            pd.MultiIndex.from_frame(first.loc[idx, PERSON]), labels
        ].to_numpy(float)
        if not np.isfinite(v).all() or np.any(v <= 0):
            raise ValueError("Expected positive ADNI baseline volumes")
        packet["volumes"] = np.full_like(raw0, np.nan)
        packet["volumes"][idx] = v
    return packet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--regions", type=Path, default=REGIONS)
    args = parser.parse_args()
    packet = prepare(args.data, read_regions(args.regions))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **packet)
    for role in ("train", "test"):
        idx = packet["split"] == role
        print(role, "A", idx.sum(), "B", (idx & packet["hasB"]).sum())


if __name__ == "__main__":
    main()
