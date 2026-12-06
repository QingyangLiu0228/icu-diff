# ICU-Diff

Conditional tabular diffusion for ICU mortality augmentation. The report uses first-24-hour YAIB mortality24 features from MIMIC-IV 3.1, with eICU-CRD 2.0 as an external test cohort. ICU-Diff, SMOTENC, CTGAN and TabDDPM augment the same development split before fitting a frozen XGBoost specification. HiRID was unavailable for the report.

## Install

On BioHPC, create the environment from the repository root.

```bash
conda env create -f environment.yml
conda activate icu-diff
```

The report used Python 3.10.20, PyTorch 2.1.0 with CUDA 11.8 and NVIDIA Tesla T4 GPUs. Each ICU-Diff fit used one GPU. The median time to the last optimizer update was about **4.5 minutes**. The full fit, including generation, validation selection and downstream fitting, took about **7.5 minutes**. Queue time is separate. Numerical equality across devices and driver versions is subject to kernel and library behavior.

For a CPU demo, use Python 3.10.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.1.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[test]'
```

Direct Python dependency versions are pinned in `pyproject.toml`. The Conda environment specifies the Python and CUDA runtimes. Each stage saves its complete effective YAML, Python and CUDA versions, GPU and Git revision alongside its local outputs.

## Public demo

```bash
export OUT_DIR=results/demo
./run_all.sh data=demo
python -m pytest -q
```

On first use, the demo fetches the mortality24 tables from a pinned YAIB build and an open MIMIC-III demo stay-to-patient map. Set `YAIB_DEMO_DIR` and `MIMIC_DEMO_STAYS` to reuse existing copies. The five stages run with real-only, ICU-Diff and SMOTENC by default. The demo uses short runs, a wider missingness tolerance and a patient-level split from the public MIMIC-III map. Its performance values are smoke-test outputs. [YAIB public demo guide](https://github.com/rvandewater/YAIB#quickstart--demo-data) · [MIMIC-III demo data and terms](https://physionet.org/content/mimiciii-demo/1.4/) · [eICU demo data and terms](https://physionet.org/content/eicu-crd-demo/2.0.1/)

## Full report runs

Request the datasets with your own PhysioNet account. Complete its credentialing, applicable training and data-use requirements. HiRID also requires contributor review for the study. [PhysioNet credentialing](https://physionet.org/settings/credentialing/) · [MIMIC-IV 3.1](https://physionet.org/content/mimiciv/3.1/) · [eICU-CRD 2.0](https://physionet.org/content/eicu-crd/2.0/) · [HiRID 1.1.1](https://physionet.org/content/hirid/1.1.1/#files)

Set the four input directories. The cohort directories each contain `dyn.parquet`, `sta.parquet` and `outc.parquet` produced by YAIB mortality24. Stage 01 constructs the 59-feature first-24-hour table, joins patient identifiers from the raw stay tables and reproduces the patient-stratified 70/15/15 MIMIC split.

```bash
export MIMIC_DIR=path/to/mimiciv/3.1
export EICU_DIR=path/to/eicu-crd/2.0
export MIMIC_COHORT_DIR=path/to/mortality24/miiv
export EICU_COHORT_DIR=path/to/mortality24/eicu
export OUT_DIR=results/full

git clone https://github.com/yandex-research/tab-ddpm.git data/tab-ddpm
git -C data/tab-ddpm checkout --detach b476257dd460b778ba09eb97f7a51d6490fa17f8
export TABDDPM_DIR="$PWD/data/tab-ddpm"

./run_all.sh data=full experiment.runtime.device=cuda
# BioHPC can run independent generators concurrently on the allocated T4s.
sbatch slurm/run_all.sbatch data=full
```

For raw-to-YAIB preparation, the optional `scripts/prepare_yaib.sh miiv` and `scripts/prepare_yaib.sh eicu` use the pinned YAIB-cohorts revision and the mortality compatibility patch from the reporting workspace. They require an existing R environment with `ricu` 0.6.0 configured for these source versions, Arrow, `fst`, `data.table` 1.14.8 and the upstream R dependencies. Set `MIMIC_COHORT_DIR` and `EICU_COHORT_DIR` to `data/yaib-exports/mortality24/miiv` and `data/yaib-exports/mortality24/eicu` afterward. Large raw cohort extraction can be run separately from GPU training. [YAIB cohort extraction setup](https://github.com/rvandewater/YAIB-cohorts)

The full profile treats TabDDPM as diagnostic and keeps all CTGAN validation-selected runs as ungated sensitivity results. The gate status and available seeds accompany each result. The full scientific run is based on five generator seeds per setting. Real-only uses one fixed classifier per retention setting.

## Configuration and independent runs

Every script takes `key=value` overrides parsed as YAML. Use a separate `OUT_DIR` for each experimental definition, or reuse the same overrides when resuming a stage. `--config-dir` accepts an alternate directory containing the same config layout.

| File | Main settings and override examples |
|---|---|
| `configs/data.yaml` | Data locations, feature and summary lists, clinical-unit bounds, lookback and split. Example `data.window_hours=24`. |
| `configs/icudiff.yaml` | `model.T`, `model.schedule`, `model.width`, `model.depth`, `model.conditioning`, `model.dropout`, `model.lr`, `model.weight_decay`, `model.steps`, `model.batch_size`, `model.ema`, `model.p_uncond`, `model.grad_clip`, checkpoint interval and sample settings. |
| `configs/baselines/` | SMOTENC neighbors, CTGAN epochs and gating, TabDDPM steps, timesteps, MLP widths, learning rate and source revision. Example `baselines.ctgan.epochs=300`. |
| `configs/xgb.yaml` | Frozen classifier hyperparameters. Example `xgb.n_estimators=300`. |
| `configs/experiment.yaml` | Retention and augmentation grids, seeds, gates, method list, runtime device and evaluation. Example `experiment.seeds=[2222,2223]`. |
| `configs/demo.yaml` | Public smoke-test overlay. Select with `data=demo`. |

Run an independent linear T=100 fit with the same settings throughout.

```bash
export OUT_DIR=results/t100-linear-demo
python scripts/01_build_data.py data=demo
python scripts/02_train_generators.py data=demo model.T=100 model.schedule=linear
python scripts/03_augment_and_train_xgb.py data=demo model.T=100 model.schedule=linear
python scripts/04_evaluate.py data=demo model.T=100 model.schedule=linear
python scripts/05_make_figures.py data=demo model.T=100 model.schedule=linear
```

Reproduce the 10% ICU-Diff ablation group on BioHPC.

```bash
export OUT_DIR=results/ablation-10
sbatch slurm/run_all.sbatch data=full 'experiment.methods=[real_only,icudiff]' \
  'experiment.retained_deaths=[10]' \
  'experiment.variants=[icudiff_t100,icudiff_linear,icudiff_unconditional]'
```

The supplementary consistency settings are `icudiff_repair` and `icudiff_reparam`. Include `icudiff` when using `icudiff_repair` because the repair reuses the validation-selected original samples. To train one generator after stage 01, submit `sbatch slurm/train_icudiff.sbatch --task 10 icudiff 2223` with the same full-run environment and configuration. On nodes with a subset of GPUs, set `ICUDIFF_GPU_IDS` to the allocated comma-separated GPU IDs.

### TabDDPM native diagnostic

Install the native CLI dependencies into the report environment with this compatibility procedure.

```bash
python -m pip install tomli==2.2.1
python - <<'PYTHON'
import subprocess
import sys
import tomli

with open("pyproject.toml", "rb") as stream:
    dependencies = tomli.load(stream)["project"]["optional-dependencies"]["native-tabddpm"]
subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-deps", *dependencies])
PYTHON
git -C "$TABDDPM_DIR" apply "$PWD/scripts/patches/tabddpm-quantile.patch"
python scripts/tabddpm_native.py data=full
```

The legacy `libzero` and `rtdl` metadata declare an older PyTorch range. The report exercised the native CLI with the pinned packages on PyTorch 2.1.0. The patch expresses the quantile subsample cap as an integer accepted by this scikit-learn version. Stage 01 must already have built the full MIMIC cohort. The native script runs training, sampling and its own evaluator on disjoint MIMIC validation subsets.

## Paper outputs

| Stage | Report outputs |
|---|---|
| 01 Build data | Table 1 cohort counts and split inputs in `cohort_summary.csv` and local Parquet tables. |
| 02 Train generators | Training-loss and checkpoint source files for the learning curves, plus generator runtime and configuration reports. |
| 03 Gate and augment | Selection and Gate 2 results, per-feature Wasserstein/KS, missingness and correlation fidelity. |
| 04 Evaluate | Table 2 AUPRC, AUROC, Brier and ECE, paired patient bootstrap, PR and reliability tables, and four SHAP beeswarms at 10% for the full profile. The same AUPRC and paired files supply the ablation table for the ablation profile. |
| 05 Make figures | Forest plot, AUPRC gain, PR curves, main and supplemental reliability diagrams, fidelity ECDF and UMAP, and ICU-Diff loss with checkpoint markers. |

`results/report_summary.csv` is the one tracked aggregate export. It records the frozen report estimates produced before the repository reorganization. The report tag identifies the source package and those archived estimates. A new run writes to its own output directory.

| Frozen report artifact | SHA-256 of its original manifest |
|---|---|
| Revised baseline evaluation | `42396976853a7366b7211225a712478189a007376ab91d5c0771134335b9163b` |
| Required ablations and interpretation | `0ebeca5a509bd846c6451c761b5eda1c981b904ffeba0d6f803ab2c8d5889030` |

## Release hygiene

Keep raw data, generated records, cohort tables, individual predictions, weights and credentials outside the Git index. The root data directory, run outputs and common binary and data formats are ignored. Before release, review `git status`, `git ls-files` and the staged change set, then run `python scripts/check_release.py`. CI uses the public demo in a clean checkout and publishes no data artifacts. The repository license covers this code. Third-party tools and datasets retain their own terms.
