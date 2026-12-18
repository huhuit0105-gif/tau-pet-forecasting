"""Artificial DK68 examples for exercising the pipeline without participant data."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from .prepare import PERSON, prepare


def make_demo(labels):
    """Return 40 development and 12 held-out examples in the archive format."""
    labels = list(labels)
    rng = np.random.default_rng(731)
    scans, refs, roles, volumes = [], [], [], []
    for cohort in ("ADNI", "A4"):
        base = rng.uniform(0.9, 1.1, 68)
        profile = rng.uniform(0.1, 1.0, 68)
        for i in range(10):
            refs.append([cohort, f"ref{i:02}", *(base + rng.normal(0, 0.04, 68))])
        for i in range(26):
            person = f"demo{i:02}"
            roles.append([cohort, person, "train" if i < 20 else "test"])
            x = rng.uniform(0.05, 0.5) * profile + rng.normal(0, 0.03, 68)
            velocity = rng.uniform(0.005, 0.045) * profile
            times = [0, int(rng.integers(1100, 2200))]
            if i < 16 or 20 <= i < 24:
                times.insert(1, int(rng.integers(365, 900)))
            for day in times:
                y = base + x + velocity * day / 365.25 + rng.normal(0, 0.04, 68)
                scans.append([cohort, person, day, *y])
            if cohort == "ADNI" and i < 20:
                volumes.append([cohort, person, *rng.uniform(500, 8000, 68)])
    with TemporaryDirectory() as folder:
        data = Path(folder)
        for name, rows, extra in [
            ("scans", scans, ["day"]),
            ("reference", refs, []),
            ("split", roles, ["split"]),
            ("volumes", volumes, []),
        ]:
            columns = PERSON + extra + ([] if name == "split" else labels)
            pd.DataFrame(rows, columns=columns).to_csv(
                data / f"{name}.csv", index=False
            )
        return prepare(data, labels)
