# Forecasting regional tau-PET change

Two people can have similar mean cortical change and different regional patterns of progression. This software forecasts change in 68 cortical regions from an individual's available scans. A regional readout uses follow-up observations from the training participants to refine the predicted differences between regions while keeping each person's predicted cortical mean unchanged.

Companion code for **Forecasting regional tau-PET change from individual trajectories and shared patterns of progression**, by Huiting Hu, Zhentao Lin, Jiazhou Chen and Osamu Yoshie, for the Alzheimer's Disease Neuroimaging Initiative.

## Try it on synthetic scans

Run from the repository root with Python 3.11 on CPU. The example generates scans locally and uses the supplied connectivity matrix. It needs no study account or further download after installation.

```sh
python -m pip install -r requirements.txt
python run.py --demo
```

The example fits on 40 synthetic participants and evaluates 12 for Task A and 8 for Task B.

| Task | Input | Target |
| --- | --- | --- |
| A | First scan and time to the final scan | Final minus first scan |
| B | First two scans, their interval and time from the second to the final scan | Final minus second scan |

Task B requires at least three visits. Each evaluation participant's final observation is masked during fitting and prediction.

```sh
# Five-fold predictions on the synthetic development sample
python run.py --demo --mode cv
# Add reaction–diffusion, Local FKPP and neural comparators
python run.py --demo --extra rd fkpp neural
```

The default demo gave spatial MSEs of approximately 0.003515 and 0.003208 for the calibrated model in Tasks A and B. These values are synthetic checks only. The runner checks that the regional readout preserves the native cortical mean and that the two error components sum to total MSE.

## How the forecast is formed

1. **Individual progression.** [engine.py](engine.py) evolves a nonnegative state using regional growth, saturation and symmetric network input. A second scan updates the participant's state and progression speed in Task B.
2. **Regional calibration.** [readout.py](readout.py) learns from predictions for training participants made by models fitted without them. A scaled individual pattern, a shared annual regional adjustment and an anchor correction form the centered forecast. Their sum across regions is zero.
3. **Comparisons.** [run.py](run.py) evaluates no change, a two-scale rate regression and a common annual map on the same splits. The common map receives the same predicted mean as the calibrated forecast. Additional comparators include conservative reaction–diffusion, a [Local FKPP adaptation](fkpp.py), and matched [MLP and residual graph networks](neural.py).

This release covers the core forecasting pipeline and the comparisons above. Separate third-party training pipelines, including STARD, and the full set of supplementary sensitivity analyses are outside its scope.

## Connectivity and study inputs

[S.csv](connectome/S.csv) contains the symmetric 68 × 68 matrix in [DK68 order](connectome/regions.txt). The [construction notes](connectome/README.md) describe the area-weighted projection, normalization and reconstruction from public sources. Only rebuilding the matrix requires NiBabel.

Obtain participant data separately from [ADNI](https://adni.loni.usc.edu/data-samples/adni-data/) and [A4/LEARN](https://www.a4studydata.org/). See [input preparation](data_prep/README.md) for source tables, QC, reference means, split reconstruction and the private archive format. No participant records, trained parameters or individual split assignments are distributed.

```sh
python run.py --data ../private/prepared/cohort.npz --mode cv --output ../private/outputs
python run.py --data ../private/prepared/cohort.npz --mode test --output ../private/outputs
```

The study's development analysis used 261 participants in Task A and 169 in Task B. The internal test analysis used 78 and 53 eligible participants, respectively. The separate 40-person development subset does not enter either command. Matching the study requires the same cohort exports, visit eligibility, participant ordering and split assignments. Local FKPP also requires training volumes.

## Reading the output

[Scores](scores.py) are computed for each participant before averaging. Files are written under `<output>/<demo or private>/<test or cv>/`. Use a different output directory to keep runs separate.

| File | Contents |
| --- | --- |
| `summary.csv` | Total, cortical-mean and spatial MSE, within-person spatial correlation, median total MSE and the between-person component of spatial error |
| `paired.csv` | Wins, mean and median paired gains, and percentile intervals from 2,000 paired bootstrap resamples within cohort and fold |
| `regional.csv` | Group means of observed and predicted regional deviations from each person's cortical mean |
| `fit_*.json` | Optimization records, tuning choices and fitted parameters, including the regional adjustment in the supplied ROI order |

MSE is in squared SUVR units. Multiply by 1,000 for tables in 10⁻³ SUVR². Positive paired gains indicate lower error or higher correlation. Correlation is undefined for a spatially constant prediction. The between-person score removes the shared annual error within cohort and, for cross-validation, within fold. Intervals condition on fixed predictions. Small numerical differences can arise from library versions and integration step counts for batches that include two-visit participants.

The example was tested with Python 3.11, NumPy 1.26.4, pandas 3.0.0, SciPy 1.17.0, PyTorch 2.1.0 and scikit-learn 1.7.1.

## License

Original software is released under the [MIT License](LICENSE). The derived matrix and its source materials have [separate attribution and license terms](connectome/README.md#sources-and-attribution). Access to ADNI and A4/LEARN data remains subject to the respective study agreements.
