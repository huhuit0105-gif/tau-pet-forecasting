"""Project the released DHSC onto 68 Desikan–Killiany cortical parcels."""
import argparse
import csv
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import nibabel as nib
import numpy as np


HERE = Path(__file__).resolve().parent
DHSC = ("https://raw.githubusercontent.com/NanHuangCC/"
        "Directed_Human_Structural_Connectome_DHSC/"
        "23a2f97814fcbf4f00a61e3ac0482cc02cfbc3ee/Data/")
FS = ("https://www.freesurfer.net/pub/dist/freesurfer/"
      "tutorial_versions_centos6/freesurfer/subjects/fsaverage/")
MATRIX = "DirectionalConnectome_D99_HCPex_LR_Log10weighted.csv"
NODES = "Nodes_informations.csv"
MILLS = "https://ndownloader.figshare.com/articles/3498446/versions/2"


def download(url):
    print("Downloading", url, flush=True)
    with urlopen(url, timeout=90) as stream:
        data = stream.read()
    if not data or data.lstrip().startswith(b"<"):
        raise OSError(f"Empty download or HTML response from {url}")
    return data


def fetch(cache):
    sources = {MATRIX: DHSC + "connections/" + MATRIX, NODES: DHSC + NODES}
    for h in ("lh", "rh"):
        sources[h + ".aparc.annot"] = FS + f"label/{h}.aparc.annot"
        sources[h + ".pial"] = FS + f"surf/{h}.pial"
    cache.mkdir(parents=True, exist_ok=True)
    for name, url in sources.items():
        if not (cache / name).exists():
            (cache / name).write_bytes(download(url))
    missing = [h + ".HCP-MMP1.annot" for h in ("lh", "rh")
               if not (cache / (h + ".HCP-MMP1.annot")).exists()]
    if missing:
        with ZipFile(BytesIO(download(MILLS))) as archive:
            for name in missing:
                (cache / name).write_bytes(archive.read(name))


def overlap(cache, labels, rows):
    """Fractions of each source parcel's full pial area in each target."""
    m = np.zeros((len(rows), len(labels)))
    for h in ("lh", "rh"):
        src, _, hcp = nib.freesurfer.read_annot(cache / f"{h}.HCP-MMP1.annot")
        dst, _, dk = nib.freesurfer.read_annot(cache / f"{h}.aparc.annot")
        v, f = nib.freesurfer.read_geometry(cache / f"{h}.pial")
        if not len(src) == len(dst) == len(v) == 163842:
            raise ValueError("Expected full-resolution fsaverage on both atlases")
        ab, ac = v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]
        tri_area = np.linalg.norm(np.cross(ab, ac), axis=1) / 2
        area = np.bincount(f.ravel(), weights=np.repeat(tri_area / 3, 3), minlength=len(v))
        targets = {k: dk.index(name.split("_", 2)[2].lower().encode())
                   for k, name in enumerate(labels) if name.startswith(f"CTX_{h.upper()}_")}
        for index, name in enumerate(hcp):
            if name == b"???":
                continue
            key = name.decode().removesuffix("_ROI").replace("_7PL", "_7Pl")
            mask = src == index
            total = area[mask].sum()
            for k, target in targets.items():
                m[rows[key], k] = area[mask & (dst == target)].sum() / total
    return m


def build(cache):
    labels = (HERE / "regions.txt").read_text(encoding="utf-8").splitlines()
    with (cache / NODES).open(encoding="utf-8-sig", newline="") as f:
        rows = {r["Region_names (HCP_MMP_1.0 + HCPex)"]: int(r["Rank"]) - 1
                for r in csv.DictReader(f)}
    c = np.loadtxt(cache / MATRIX, delimiter=",")
    m = overlap(cache, labels, rows)
    a = m.T @ c @ m
    np.fill_diagonal(a, 0)
    scale = ((a + a.T) / 2).sum(axis=1).mean()
    w = a / scale
    return (w + w.T) / 2


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=HERE / ".cache")
    parser.add_argument("--output", type=Path, default=HERE / "S.csv")
    args = parser.parse_args()
    fetch(args.cache)
    s = build(args.cache)
    if s.shape != (68, 68) or np.count_nonzero(np.triu(s, 1)) != 1496:
        raise ValueError("Unexpected projected graph. Check input versions and label order.")
    np.savetxt(args.output, s, delimiter=",", fmt="%.17g")
    print(f"Wrote {args.output} with mean node strength {s.sum(axis=1).mean():.8f}")
