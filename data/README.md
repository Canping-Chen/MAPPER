# Data

MAPPER's example inputs. The small survival tables live here in the repo; the
large slides and bulk expression matrices (each > 100 MB) are published as assets
on the GitHub **Release** [`data-v1`](https://github.com/Canping-Chen/MAPPER/releases/tag/data-v1)
and downloaded by `example/run_mapper_example.ipynb`.

## Files

| file | location | size | contents |
|---|---|---|---|
| `TCGA_PRAD_TPM_PFI_survival.csv` | in repo | 12 KB | PRAD teacher survival (`submitter_id, survival_time, vital_status`) |
| `TCGA_GBM_TPM_OS_survival.csv` | in repo | 8 KB | GBM teacher survival |
| `GSM7211257_PRAD.h5ad` | Release `data-v1` | 285 MB | PRAD Visium slide, directly usable |
| `GBM_03422_SCT.h5ad` | Release `data-v1` | 793 MB | GBM Visium slide, directly usable |
| `GBM_25526_SCT.h5ad` | Release `data-v1` | 450 MB | GBM Visium slide, directly usable |
| `TCGA_PRAD_TPM_PFI_expression.csv.gz` | Release `data-v1` | ~110 MB | PRAD bulk teacher, genes × samples, `log2(TPM+1)` |
| `TCGA_GBM_TPM_OS_expression.csv.gz` | Release `data-v1` | ~72 MB | GBM bulk teacher, genes × samples, `log2(TPM+1)` |

Release asset URL pattern:
`https://github.com/Canping-Chen/MAPPER/releases/download/data-v1/<file>`

## Spatial data — sources

- **PRAD** — `GSM7211257_PRAD.h5ad`: a 10x **Visium** human prostate
  adenocarcinoma section, NCBI **GEO accession `GSM7211257`**. `adata.X` is raw
  counts (float32); `obs['celltype']` (27 classes); `obsm['spatial']`.
- **GBM** — `GBM_03422_SCT.h5ad`, `GBM_25526_SCT.h5ad`: 10x **Visium**
  glioblastoma sections, NCBI **GEO series `GSE276841`** (samples `GBM_03422`,
  `GBM_25526`). `adata.X` is `log1p(SCT)`; raw counts in
  `layers['Spatial_counts']`; `obs['Morphology']` (3 classes); `obsm['spatial']`.

Each `.h5ad` is provided ready to pass straight to `mapper()` — no further
preprocessing is required.

## Bulk teachers

`TCGA_*` expression and survival were exported from **TCGA** (NCI GDC) with the R
scripts in [`../public/`](../public). Expression is **genes (rows) × samples
(columns)**, values `log2(TPM+1)`; load and transpose to samples × genes. Only
Primary Tumour aliquots are included.
