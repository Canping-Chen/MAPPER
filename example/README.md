# Examples & Tutorials

Three runnable notebooks covering MAPPER's main usage patterns. Each starts with a
`0. Installation` cell (`pip install git+https://github.com/Canping-Chen/MAPPER.git`)
and runs top to bottom.

| notebook | what it shows | data |
|---|---|---|
| [`01.PRAD_SU2C.ipynb`](01.PRAD_SU2C.ipynb) | **Single slide**, survival mode. Runs MAPPER on one Visium prostate slide with the SU2C mCRPC teacher and visualizes the three groups (Score map, positive/background/negative map, and group composition per cell type). | Downloaded automatically from the [`data-v1` Release](https://github.com/Canping-Chen/MAPPER/releases/tag/data-v1). |
| [`02.PAAD_TCGA.ipynb`](02.PAAD_TCGA.ipynb) | **Multiple slides** scored together in **survival** mode (`section_key='sample_id'`), validated with a Kaplan–Meier / log-rank split. | Not bundled — 13 PAAD Visium slides (GEO GSE277783) + TCGA-PAAD teacher; set the path variables. |
| [`03.GBM_mutation.ipynb`](03.GBM_mutation.ipynb) | **Multiple slides** scored together in **mutation (classification)** mode, with IDH-group predicted proportions and a sequencing-depth control. | Not bundled — 36 glioma slides + TCGA-GBMLGG IDH-label teacher; set the path variables. |

Only Tutorial 1 ships its data (via the Release); Tutorials 2 and 3 show the exact
multi-slide API on cohorts too large to redistribute, with their sources documented
in [`../data/README.md`](../data/README.md).

## Requirements

`python >= 3.10` with MAPPER installed (`pip install git+https://github.com/Canping-Chen/MAPPER.git`),
plus `jupyter`. Runs on CPU; a GPU is used only by the optional GraphVAE denoiser.

## Run

```bash
jupyter notebook example/01.PRAD_SU2C.ipynb      # then Run All
```
or headless:
```bash
jupyter nbconvert --to notebook --execute example/01.PRAD_SU2C.ipynb
```
