"""Convert authorized Berkeley, ADNIMERGE2 and A4/LEARN exports into private tables."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from prepare import PERSON, REGIONS, read_regions


def read(path):
    return pd.read_csv(path, dtype={"PTID": str, "BID": str}, low_memory=False)


def days(column):
    if pd.api.types.is_numeric_dtype(column):
        return column
    return (pd.to_datetime(column) - pd.Timestamp("1970-01-01")).dt.days


def nearest(first, measurements, field, window):
    candidates = first[["PTID", "day"]].merge(
        measurements[["PTID", "date", field]], on="PTID"
    )
    candidates["gap"] = (candidates.day - candidates.date).abs()
    eligible = candidates.loc[candidates.gap <= window].sort_values(["gap", "date"])
    return eligible.drop_duplicates("PTID").set_index("PTID")[field]


def legacy_partition(endpoints):
    """Earlier allocation before amyloid and current QC selection, sorted by person and date."""
    gap = endpoints.groupby("PTID").day.diff()
    pair = (
        gap.between(180, 1095)
        & endpoints.complete
        & endpoints.complete.shift(fill_value=False)
    )
    ids = np.unique(endpoints.loc[pair, "PTID"].to_numpy(str))
    shuffled = np.random.default_rng(20260930).permutation(ids)
    held = set(shuffled[: int(np.ceil(0.20 * len(ids)))])
    return {pid: "test" if pid in held else "train" for pid in ids}


def adni_tables(directory, berkeley, labels):
    suvr = [r + "_SUVR" for r in labels]
    volume = [r + "_VOLUME" for r in labels]
    old = read(berkeley)
    old["day"] = days(old.SCANDATE)
    old = old[["PTID", "day", "qc_flag", *suvr]].rename(columns=dict(zip(suvr, labels)))
    old = (
        old.dropna(subset=["PTID", "day"])
        .drop_duplicates()
        .sort_values(["PTID", "day"])
    )
    old = old.loc[old.groupby("PTID").day.transform("size") >= 2].copy()
    old["complete"] = np.isfinite(old[labels].to_numpy(float)).all(axis=1)
    historical = legacy_partition(old)

    tau = read(directory / "UCBERKELEY_TAU_6MM.csv")
    tau["day"] = days(tau.SCANDATE)
    tau = tau.loc[
        tau.TRACER.eq("FTP")
        & tau.IMAGE_RESOLUTION.eq("6mm")
        & np.isfinite(tau[suvr].to_numpy(float)).all(axis=1)
    ]
    # Target QC is from the original export. Verify every ROI against ADNIMERGE2.
    matched = old.loc[old.qc_flag.eq(2)].merge(
        tau.drop(columns="qc_flag"), on=["PTID", "day"], validate="one_to_one"
    )
    target = matched.loc[
        (matched[labels].to_numpy() == matched[suvr].to_numpy()).all(axis=1)
    ]
    first = target.sort_values("day").drop_duplicates("PTID")

    amy = read(directory / "UCBERKELEY_AMY_6MM.csv")
    amy["date"] = days(amy.SCANDATE)
    amy = amy.loc[
        amy.qc_flag.eq(2) & amy.IMAGE_RESOLUTION.eq("6mm") & amy.AMYLOID_STATUS.notna()
    ]
    amy = amy.drop_duplicates(["PTID", "date"]).copy()
    amy["status"] = amy.AMYLOID_STATUS.astype(str).str.strip().str.lower()
    status = nearest(first, amy, "status", 730.5)
    positive = status.index[status.isin(["1", "1.0", "positive"])]
    target = target.loc[target.PTID.isin(positive)]
    volumes = None
    if set(volume).issubset(first.columns):
        volumes = first.loc[first.PTID.isin(positive), ["PTID", *volume]].copy()
        volumes.columns = ["participant", *labels]
        volumes["cohort"] = "ADNI"

    # The reference pool excludes everyone in the original longitudinal file.
    ref = tau.loc[tau.qc_flag.eq(2) & ~tau.PTID.isin(old.PTID)].copy()
    ref = ref.sort_values(["PTID", "day"]).drop_duplicates("PTID")
    status = nearest(ref, amy, "status", 730.5)
    dx = read(directory / "DXSUM.csv")
    dx["date"] = days(dx.EXAMDATE)
    dx["diagnosis"] = pd.to_numeric(
        dx.DIAGNOSIS.replace({"CN": 1, "MCI": 2, "Dementia": 3}), errors="coerce"
    )
    dx = dx.loc[
        dx.groupby(["PTID", "date"]).diagnosis.transform("nunique").eq(1)
        & dx.diagnosis.isin([1, 2, 3])
    ]
    diagnosis = nearest(ref, dx, "diagnosis", 365.25)
    eligible = status.isin(["0", "0.0", "negative"]) & diagnosis.reindex(
        status.index
    ).eq(1)
    ref = ref.loc[ref.PTID.isin(status.index[eligible]), ["PTID", *suvr]].copy()
    ref.columns = ["participant", *labels]
    scans = target[["PTID", "day", *labels]].rename(columns={"PTID": "participant"})
    return scans.assign(cohort="ADNI"), ref.assign(cohort="ADNI"), historical, volumes


def a4_tables(clinical, labels):
    tau = read(clinical / "External Data/imaging_SUVR_tau.csv")
    subj = read(clinical / "Derived Data/SUBJINFO.csv")
    pet = read(clinical / "External Data/imaging_PET_VA.csv")
    cdr = read(clinical / "Raw Data/cdr.csv")
    native = [r[7:].lower() + "_" + r[4:6].lower() + "_VOI" for r in labels]
    tau = tau.loc[tau.scan_analyzed.eq("Yes") & tau.brain_region.isin(native)]
    screening = pet.loc[pet.VISCODE.eq(2)].set_index("BID").overall_score
    placebo = subj.loc[subj.TX.eq("Placebo"), "BID"]
    target = tau.loc[
        tau.SUBSTUDY.eq("A4")
        & tau.BID.isin(placebo)
        & tau.BID.map(screening).eq("positive")
    ]
    index = ["BID", "VISCODE", "scan_number", "scan_date_DAYS_T0"]
    scans = target.pivot(index=index, columns="brain_region", values="suvr_crus")
    scans = (
        scans.reindex(columns=native)
        .dropna()
        .reset_index()[["BID", "scan_date_DAYS_T0", *native]]
    )
    scans.columns = ["participant", "day", *labels]

    cu = cdr.loc[cdr.VISCODE.eq(1) & cdr.DONE.eq("Yes") & cdr.CDGLOBAL.eq(0), "BID"]
    learn = subj.loc[subj.LEARNFL.eq(1), "BID"]
    base = tau.loc[
        tau.SUBSTUDY.eq("LEARN")
        & tau.BID.isin(learn)
        & tau.BID.isin(cu)
        & tau.BID.map(screening).eq("negative")
        & pd.to_numeric(tau.VISCODE, errors="coerce").eq(6)
        & pd.to_numeric(tau.scan_number, errors="coerce").eq(1)
    ]
    ref = base.pivot(index="BID", columns="brain_region", values="suvr_crus")
    ref = ref.reindex(columns=native).dropna().reset_index()
    ref.columns = ["participant", *labels]
    return scans.drop_duplicates().assign(cohort="A4"), ref.assign(cohort="A4")


def assign(scans, historical):
    """Allocate participants from cohort, ID and visit days only."""
    groups = scans.sort_values("day").groupby(PERSON).day
    m = groups.agg(
        horizon=lambda x: (x.iloc[-1] - x.iloc[1]) / 365.25 if len(x) >= 3 else -1
    ).reset_index()
    m["bin"] = np.select(
        [m.horizon.ge(4), m.horizon.ge(2)], ["long", "paired"], "other"
    )
    m["split"] = m.participant.map(historical).where(m.cohort.eq("ADNI"))
    rng = np.random.default_rng(20261208)
    for _, group in m.loc[m.split.isna()].groupby(["cohort", "bin"], sort=True):
        order = rng.permutation(group.sort_values("participant").index)
        m.loc[order, "split"] = "train"
        m.loc[order[: max(1, round(0.2 * len(group)))], "split"] = "test"
    rng = np.random.default_rng(20261209)
    for cohort, count in [("ADNI", 8), ("A4", 12)]:
        for band in ["paired", "long"]:
            pool = m.loc[m.cohort.eq(cohort) & m.bin.eq(band) & m.split.eq("train")]
            selected = rng.choice(
                pool.sort_values("participant").index, count, replace=False
            )
            m.loc[selected, "split"] = "prototype"
    return m[[*PERSON, "split"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--adni", type=Path, required=True, help="ADNIMERGE2 CSV exports"
    )
    parser.add_argument(
        "--berkeley", type=Path, required=True, help="Original longitudinal tau CSV"
    )
    parser.add_argument("--a4", type=Path, required=True, help="A4 Clinical directory")
    parser.add_argument(
        "--out", type=Path, required=True, help="New private output directory"
    )
    parser.add_argument("--regions", type=Path, default=REGIONS)
    args = parser.parse_args()
    labels = read_regions(args.regions)
    adni, adni_ref, historical, volumes = adni_tables(args.adni, args.berkeley, labels)
    a4, learn = a4_tables(args.a4, labels)
    scans = pd.concat([adni, a4], ignore_index=True)
    ref = pd.concat([adni_ref, learn], ignore_index=True)
    roles = assign(scans[[*PERSON, "day"]], historical)
    args.out.mkdir(parents=True, exist_ok=False)
    scans.to_csv(args.out / "scans.csv", index=False)
    ref.to_csv(args.out / "reference.csv", index=False)
    roles.to_csv(args.out / "split.csv", index=False)
    if volumes is not None:
        volumes.to_csv(args.out / "volumes.csv", index=False)
    print(roles.groupby(["cohort", "split"]).size())
    print("Reference counts", ref.groupby("cohort").size().to_dict())


if __name__ == "__main__":
    main()
