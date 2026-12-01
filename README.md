# MAPPER: Mapping Associated Phenotype Programs to Expression-Resolved Niches

MAPPER is a learning-transfer framework that trains a phenotype-specific *teacher*
on clinically annotated bulk transcriptomic cohorts and applies the frozen model to
single-cell or spatial transcriptomic data. By jointly scoring each cell or spot and
its physically defined neighbourhood against outcome-informed reference levels derived
from the bulk cohort, MAPPER produces calibrated **positive / background / negative**
maps of phenotype-associated tissue niches. These maps support downstream survival
validation and spatial analyses of niche composition, co-localization and cellular
organization across two- and three-dimensional tissues.

![MAPPER overview](https://canpingtyporaimages.oss-cn-hongkong.aliyuncs.com/20261121140016_5lsHYz_image-20261121140001900.png)

The same frozen teacher supports two phenotype types:

- **survival** — a Cox teacher trained on a bulk cohort with time + event labels
  (e.g. TCGA PFI/OS, SU2C OS).
- **classification** — a teacher trained on a categorical label such as a mutation
  status (e.g. IDH-mut vs IDH-wt) or treatment response.

---

## System Requirements

### Hardware requirements

MAPPER runs on CPU. A CUDA GPU is recommended only for the optional GraphVAE denoiser.
The reference machine had **64 GB RAM** and an **RTX 4090 Laptop GPU (16 GB VRAM)**.

### Software requirements

**OS:** tested on Linux; the Python stack is platform-independent and also runs on
macOS and Windows.

**Python dependencies** (versions used for the published results):

| package | version |
|---|---|
| python | 3.13 |
| torch | 2.11 (+cu130) |
| numpy | 2.4 |
| scipy | 1.17 |
| pandas | 2.3 |
| scikit-learn | 1.8 |
| anndata | 0.12 |
| scanpy | 1.12 |
| lifelines | 0.30 |

MAPPER depends on `torch` (teacher MLP, objective functions, and the GraphVAE
denoiser). Newer or slightly older versions of the scientific stack generally work;
the table records the exact versions behind the paper.

---

## How to install

MAPPER requires **Python >= 3.10**.

```bash
# from a clone
git clone https://github.com/Canping-Chen/MAPPER.git
cd MAPPER
pip install -e .

# or directly from GitHub
pip install git+https://github.com/Canping-Chen/MAPPER.git
```

`import MAPPER` then works anywhere. The GPU build of PyTorch may need to be installed
manually to match your CUDA version (see the [PyTorch install guide](https://pytorch.org/get-started/locally/)).

---

## Quick start in python

```python
from MAPPER.api import mapper

adata = mapper(
    adata, bulk_expr, bulk_meta,     # slide; bulk teacher (genes x samples) + clinical table
    phenotype_type="survival",       # or "classification" for a mutation / response label
    survival_time_col="survival_time",
    survival_event_col="vital_status",
    platform="visium",               # "visium" | "visium_hd" | "xenium" | "scrna" | ...
)
# adds adata.obs['MAPPER.Score'] and adata.obs['MAPPER.Group'] (positive / background / negative)
```

`bulk_expr` is **samples x genes** (transpose the `genes x samples` CSVs under `data/`).
For a classification teacher pass `phenotype_type="classification"`, `label_col=...`
and `positive_class=...` instead of the survival columns. To score many slides in a
single calibrated run, pass `section_key="sample_id"`.

---

## Examples & Tutorials

Three runnable notebooks under [`example/`](example/) cover the main usage patterns.
Each begins with a `0. Installation` cell and runs end to end.

| notebook | what it shows | data |
|---|---|---|
| [`01.PRAD_SU2C.ipynb`](example/01.PRAD_SU2C.ipynb) | **single slide**, survival mode: run MAPPER on one Visium slide with the SU2C teacher and visualize the three groups | downloaded automatically from the [`data-v1` Release](https://github.com/Canping-Chen/MAPPER/releases/tag/data-v1) |
| [`02.PAAD_TCGA.ipynb`](example/02.PAAD_TCGA.ipynb) | **multiple slides** scored together in **survival** mode (`section_key`), with a Kaplan–Meier / log-rank readout | not bundled; sources noted in the notebook |
| [`03.GBM_mutation.ipynb`](example/03.GBM_mutation.ipynb) | **multiple slides** scored together in **mutation (classification)** mode, with IDH-group predicted proportions | not bundled; sources noted in the notebook |

Example inputs and their provenance are documented in [`data/README.md`](data/README.md).
The R scripts that export the TCGA bulk teachers (expression/survival and mutation
labels) are in [`public/`](public/).

---

## How to Cite MAPPER

Manuscript in preparation. Please check back here for the citation and DOI.

---

## License

MAPPER is released under the [MIT License](LICENSE).
