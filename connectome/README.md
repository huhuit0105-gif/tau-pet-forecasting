# Cortical connectivity matrix

`S.csv` is the symmetric 68 × 68 matrix used for forecasting. Rows and columns
follow `regions.txt` (left hemisphere, then right). The file contains no header
or row index. It contains only weights derived from public reference data.

```python
import numpy as np
S = np.loadtxt("connectome/S.csv", delimiter=",")
exposure = x @ S  # x has one column per region in regions.txt order
```

## Optional reconstruction

From the repository root, run the following commands to rebuild the matrix
in a separate file and compare it with the supplied version.

```sh
python -m pip install numpy nibabel
python connectome/build.py --output connectome/.cache/rebuilt.csv
python -c "import numpy as n; load=lambda f:n.loadtxt(f,delimiter=','); n.testing.assert_allclose(load('connectome/.cache/rebuilt.csv'),load('connectome/S.csv'),rtol=1e-12,atol=1e-14)"
```

The script downloads eight files into `connectome/.cache/` and reuses existing
files. If Figshare blocks a direct download, obtain `lh.HCP-MMP1.annot` and
`rh.HCP-MMP1.annot` from [Mills, version 2](https://doi.org/10.6084/m9.figshare.3498446.v2)
and place them in that folder. For an offline rebuild, put all eight files
in one directory and use `--cache path/to/files --output path/to/S.csv`.
Running the script without `--output` regenerates `connectome/S.csv`.

1. Read the released log-weighted DHSC matrix
   `DirectionalConnectome_D99_HCPex_LR_Log10weighted.csv`. Use the one-based
   `Rank` field of `Nodes_informations.csv` for its row and column order.
2. On each hemisphere of standard fsaverage, align `{lh,rh}.HCP-MMP1.annot`
   with `{lh,rh}.aparc.annot` by vertex index. Each vertex receives a third of
   the area of each adjacent triangle on `{lh,rh}.pial`. The entry M[i,k] is
   the fraction of source parcel i's full area overlapping target parcel k.
   Uncovered area retains zero weight. All 360 cortical parcels contribute,
   and the 66 subcortical rows of M are zero.
3. Compute A = Mᵀ C M and zero its diagonal. Divide A by the mean row sum of
   (A + Aᵀ)/2, then average the scaled matrix with its transpose. The scale
   factor is 502.7248882310. S has 1,496 connected pairs and mean node
   strength 1.

## Sources and attribution

The projection, removal of self-connections, scaling and symmetrization are
adaptations made for this study. Please retain the source credits when
redistributing the matrix.

- Huang N et al. [Directed human structural connectome](https://doi.org/10.64898/2026.06.16.732559).
  [DHSC data at commit 23a2f97](https://github.com/NanHuangCC/Directed_Human_Structural_Connectome_DHSC/tree/23a2f97814fcbf4f00a61e3ac0482cc02cfbc3ee#license),
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- Mills K (2016). [HCP-MMP1.0 projected on fsaverage, version 2](https://doi.org/10.6084/m9.figshare.3498446.v2),
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Original
  cortical parcellation by [Glasser et al. (2016)](https://doi.org/10.1038/nature18933).
- The General Hospital Corporation, [FreeSurfer fsaverage](https://www.freesurfer.net/pub/dist/freesurfer/tutorial_versions_centos6/freesurfer/subjects/fsaverage/).
  The pial surfaces and [Desikan–Killiany annotations](https://doi.org/10.1016/j.neuroimage.2006.01.021)
  are covered by the [FreeSurfer Software License Agreement](FREESURFER-LICENSE.txt).
  The original surfaces, annotations and upstream DHSC files remain with
  their respective providers.
