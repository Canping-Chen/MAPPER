# MAPPER example

A self-contained, runnable walkthrough of MAPPER on two example slides. It mirrors
the paper's analysis notebooks (`../analysis/01.prad_tcga.ipynb`,
`../analysis/04.gbm_03422.ipynb`) but fetches everything it needs so it runs from
a clean environment.

## What it does
`run_mapper_example.ipynb`:
1. **Gets the code** — clones `https://github.com/Canping-Chen/MAPPER` and imports
   the `MAPPER` package (the repo root *is* the package).
2. **Downloads the data** from the repo's GitHub **Release** (`data-v1`): two
   directly-usable `.h5ad` slides + matched TCGA bulk teachers.
3. **Runs MAPPER** exactly as in the analysis notebooks:
   - **PRAD** — Visium `GSM7211257`, teacher TCGA-PRAD (PFI), `platform="visium"`.
   - **GBM** — Visium `GSE276841` / `GBM_03422`, teacher TCGA-GBM (OS),
     `platform="visium", denoise="graphvae"`.
4. Plots the per-spot `MAPPER.Score` and the three-way `MAPPER.Group`
   (positive / background / negative) and tabulates which annotations fall in the
   positive niche.

## Requirements
`python>=3.10` with `scanpy`/`anndata`, `torch`, `scikit-learn`, `pandas`,
`matplotlib`, plus `git`. Runs on CPU; a GPU is used only by the optional
GraphVAE denoiser (the GBM case). The PRAD download is ~0.4 GB, GBM adds ~0.8 GB.

## Run
```bash
jupyter notebook run_mapper_example.ipynb      # then Run All
```
or headless:
```bash
jupyter nbconvert --to notebook --execute run_mapper_example.ipynb
```

## Data sources
See the repo's [`data/README.md`](../data/README.md) for full provenance. In
short: PRAD slide = NCBI GEO **GSM7211257**; GBM slide = NCBI GEO **GSE276841**;
bulk teachers = **TCGA** (GDC), exported with the R scripts in `public/`.
