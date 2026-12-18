# Preparing private tau-PET inputs

Use the scripts from the repository root with NumPy and pandas. Keep all participant
tables, the generated archive and participant-level outputs outside the repository.
The code accepts local exports obtained through the relevant study data access
processes. It ships no participant records or split lists.

## From cohort exports

Use the same snapshots and participant identifiers throughout. The following
commands create a new private directory and then write the archive.

```sh
python data_prep/from_cohorts.py --adni ../private/adnimerge2 --berkeley ../private/berkeley_tau.csv --a4 ../private/Clinical --out ../private/prepared
python data_prep/prepare.py --data ../private/prepared --output ../private/prepared/cohort.npz
```

### ADNI

Use one original Berkeley tau export and the three named tables from
ADNIMERGE2 (v0.1.1 in this study). For R tables, export factors as labels,
dates as ISO dates or days since 1970-01-01, and numbers at original precision.
Keep the column names and omit row names. Each `<ROI>` is one of the 68 names
in [regions.txt](../connectome/regions.txt).

| Input | Columns |
| --- | --- |
| Original Berkeley longitudinal tau export (`--berkeley`) | `PTID`, `SCANDATE`, `qc_flag`, all `<ROI>_SUVR` |
| `UCBERKELEY_TAU_6MM.csv` | Same columns plus `TRACER`, `IMAGE_RESOLUTION`, optionally all `<ROI>_VOLUME` |
| `UCBERKELEY_AMY_6MM.csv` | `PTID`, `SCANDATE`, `IMAGE_RESOLUTION`, `qc_flag`, `AMYLOID_STATUS` |
| `DXSUM.csv` | `PTID`, `EXAMDATE`, `DIAGNOSIS` |

The original Berkeley input represents the unfiltered visit rows of the
longitudinal interval export, one row per person and acquisition day. Include
incomplete and failed visits when reconstructing the original sequence. These
visits affect which examinations were adjacent in the earlier allocation.
Use the non-PVC cortical SUVRs referenced to inferior cerebellar gray matter.

The original longitudinal pool had 587 participants with at least two dates.
Eligible tau visits had quality code 2 in that export and an exact match on
participant, day and all 68 finite SUVRs in the ADNIMERGE2 6-mm flortaucipir
(`FTP`) table. QC codes differ between snapshots. Applying both QC filters
to the forecast sample would drop visits that were retained in the study.
The matched sample had 568 participants and 1,428 visits before amyloid selection.

At the first eligible tau visit, use the nearest 6-mm amyloid scan with quality
code 2 and a recorded classification within 730.5 days. Resolve ties toward
the earlier date. The amyloid examination can occur after the first tau scan.
This retrospective classification selects the amyloid-positive forecast group.

For the reference, exclude everyone from the original longitudinal pool.
Take each remaining participant's earliest complete 6-mm FTP scan with
quality code 2 in ADNIMERGE2. Require a negative amyloid classification under
the same date rule and normal cognition (`CN` or 1) on the nearest eligible
diagnosis within 365.25 days. Exclude dates with conflicting diagnoses.
No tau threshold is applied.

### A4 and LEARN

Point `--a4` at the directory containing these four files.

| File | Used fields |
| --- | --- |
| `External Data/imaging_SUVR_tau.csv` | `BID`, `VISCODE`, `scan_number`, `scan_date_DAYS_T0`, `SUBSTUDY`, `scan_analyzed`, `brain_region`, `suvr_crus` |
| `Derived Data/SUBJINFO.csv` | `BID`, `TX`, `LEARNFL` |
| `External Data/imaging_PET_VA.csv` | `BID`, `VISCODE`, `overall_score` |
| `Raw Data/cdr.csv` | `BID`, `VISCODE`, `DONE`, `CDGLOBAL` |

Use complete analyzed A4 scans from the placebo arm with a positive amyloid
screen at visit 2. The converter uses the cerebellar crus reference, maps
labels such as `bankssts_lh_VOI` to `CTX_LH_BANKSSTS`, and collapses identical
same-day rows. LEARN supplies the A4 reference. Use the analyzed visit 6,
scan 1 baseline with a negative amyloid screen at visit 2 and a completed
global CDR of 0 at visit 1. Each reference contributes one scan.

## Participant allocation

The converter reproduces the split algorithm from visit metadata and scan
completeness. Recreating the same individuals requires the original snapshots,
visit eligibility and identifier ordering. A later download can change the split
even when aggregate sample sizes match.

1. From the original Berkeley sequence, identify participants with at least one
   adjacent pair 180–1,095 days apart with 68 finite values at both visits.
   Shuffle their sorted identifiers and hold out the first 20%, rounded up.
   This earlier allocation involved 387 participants. Of these, 189 entered
   the current amyloid-positive sample, retaining 153 development and 36 test assignments.
2. Assign the remaining ADNI participants and all A4 participants by cohort
   and second-to-final horizon (at least four years, two to less than four
   years, or other). Randomly reserve approximately 20% per stratum for testing.
   This step includes singletons.
3. From training participants with three or more visits, reserve 8 ADNI and
   12 A4 participants in each of the two longer horizon bands for prototype
   development. Exclude these 40 people and all singletons from the archive.
4. Within each cohort, shuffle the remaining development participants and
   split them into five folds. Keep these assignments for both tasks. Task B
   selects participants with three or more eligible visits.

| Cohort | Amyloid positive | Reference | Development A / B | Test A / B |
| --- | ---: | ---: | ---: | ---: |
| ADNI | 227 | 157 | 151 / 76 | 41 / 23 |
| A4 | 196 | 54 (LEARN) | 110 / 93 | 37 / 30 |
| Total | 423 | 211 | 261 / 169 | 78 / 53 |

## From harmonized tables

If eligibility and allocation have already been established locally, call
`prepare.py` directly. Each CSV uses `cohort` (`ADNI` or `A4`) and a local
`participant` string as its joint key. Supply the 68 regional columns under
the exact names in [regions.txt](../connectome/regions.txt).

| Private file | Contents |
| --- | --- |
| `scans.csv` | One complete eligible visit per person and numeric `day`, with 68 raw SUVRs. Days need only share the same origin within each person. |
| `reference.csv` | One scan per independent reference participant with 68 raw SUVRs. Label LEARN rows `A4`. |
| `split.csv` | One row per person in scans.csv with `split` equal to `train`, `test`, `prototype` or `singleton`. |
| `volumes.csv` (optional) | One row per ADNI training participant with 68 positive regional volumes from the first eligible scan. Only the Local FKPP comparator needs these values. |

The generated archive contains participant keys, cohort, split, and
`outer_fold` (0–4 for development, −1 for testing). Its `roi_names` set the column
order of `raw0`, `raw1`, `last`, `s0` and optional `volumes`. The first three
arrays contain uncorrected visit SUVRs. Each row of `s0` contains the participant's
cohort reference mean. The model handles baseline adjustment. Volumes outside
ADNI training rows are NaN.

`dt` spans the first and final visits. `early` spans the first and second.
Both are in years (days divided by 365.25). Task A uses `raw0` and `dt`.
Task B uses both input scans and forecasts over `dt - early` only when `hasB`
is true. For two-visit participants, `raw1` repeats `raw0` and `early` is an
unused placeholder of 1 year. The last scan is always the target.
