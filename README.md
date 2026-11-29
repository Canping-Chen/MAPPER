# MAPPER

MAPPER (Mapping Associated Phenotype Programs to Expression-Resolved Niches) is a learning-transfer framework that trains a phenotype-specific teacher on clinically annotated bulk transcriptomic cohorts and applies the frozen model to single-cell or spatial transcriptomic data. By jointly scoring each cell or spot and its physically defined neighbourhood against outcome-informed reference levels derived from the bulk cohort, MAPPER produces calibrated positive, background and negative maps of phenotype-associated tissue niches. These maps support downstream survival validation and spatial analyses of niche composition, co-localization and cellular organization across two- and three-dimensional tissues.

![image-20261121140001900](https://canpingtyporaimages.oss-cn-hongkong.aliyuncs.com/20261121140016_5lsHYz_image-20261121140001900.png)

## Repository layout

| path | contents |
|---|---|
| `*.py`, `resources/` | the **MAPPER** package (the repo root is the package; `import MAPPER`) |
| `example/` | a self-contained, runnable walkthrough — start here |
| `data/` | example survival tables + provenance of the large datasets |
| `public/` | R scripts that export the TCGA bulk teachers (expression/survival and mutation labels) |

## Quick start

The fastest way to see MAPPER run end to end is the example notebook, which
fetches the code, downloads two example slides with their matched TCGA teachers,
and runs MAPPER on both:

```bash
jupyter notebook example/run_mapper_example.ipynb      # then Run All
```

Minimal call:

```python
from MAPPER.api import mapper
adata = mapper(
    adata, bulk_expr, bulk_meta,     # slide; bulk teacher (genes×samples) + its clinical table
    phenotype_type="survival",       # or "classification" for a mutation/response label
    survival_time_col="survival_time", survival_event_col="vital_status",
    platform="visium",
)
# adds adata.obs['MAPPER.Score'] and adata.obs['MAPPER.Group'] (positive/background/negative)
```

## Data

The example inputs and their sources are documented in [`data/README.md`](data/README.md).
Small survival tables are in `data/`; the directly-usable `.h5ad` slides and the
TCGA expression matrices (each > 100 MB) are published as assets on the
[`data-v1` Release](https://github.com/Canping-Chen/MAPPER/releases/tag/data-v1).
Spatial sources: PRAD = NCBI GEO **GSM7211257**, GBM = NCBI GEO **GSE276841**;
bulk teachers are from **TCGA** (GDC).

## Exporting your own bulk teachers

`public/export_tcga_expr_and_survival.R` and `public/export_tcga_mutation_labels.R`
(R + Bioconductor `TCGAbiolinks`) build the `genes × samples` `log2(TPM+1)`
expression matrix with a matched survival or mutation-label table for any TCGA
cohort.
