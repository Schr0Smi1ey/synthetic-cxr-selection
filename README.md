# Synthetic CXR selection pipeline

**Authors:** Sarafat Karim ([Schr0Smi1ey](https://github.com/Schr0Smi1ey)), Farid Hossen Rehad ([farid22022](https://github.com/farid22022))

## Overview

This is the code for our undergraduate thesis. We check whether picking the right synthetic chest
X-rays helps a classifier more than adding random synthetic images or rebalancing the real data.

We train a DenseNet-121 to find four diseases (Lung Opacity, Atelectasis, Enlarged Cardiomediastinum,
Consolidation) from a small set of MIMIC-CXR images. Each batch has 16 real images and 16 extra images.
The arms differ only in where the extra images come from:

| Arm | Extra images |
|-----|--------------|
| A1 | none, only more real images |
| A2 | real images, rebalanced |
| A3 | random synthetic images |
| A4 | synthetic images most similar to the real ones |
| A5 | synthetic images that cover the most variety |
| A6 | synthetic images a real-only model finds hardest |

We use two synthetic image pools (P1 and P2) and give every arm the same number of images (7,875).
All models are tested once on CheXpert patients. The configs hold the exact settings we used.

## Pipeline

| Stage | Script | What it does |
|-------|--------|--------------|
| 01 | `pipelines/01_data_prep.py` | Builds the real training cohort, the development set and the CheXpert test cohort |
| 02 | `pipelines/02_generation.py` | Writes prompts and generates the P1 and P2 candidate pools with RoentGen-v2 |
| 03 | `pipelines/03_embedding.py` | RAD-DINO features, the real-only proxy model and its difficulty scores |
| 04 | `pipelines/04_selection.py` | Picks the images for every arm under the same quotas |
| 05 | `pipelines/05_training.py` | Trains one DenseNet-121 per arm configuration and seed (18 x 10 = 180 runs) |
| 06 | `pipelines/06_checkpoint_choice.py` | Chooses one common checkpoint from development data only |
| 07 | `pipelines/07_evaluation.py` | Scores every run once on the CheXpert test cohort |
| 08 | `pipelines/08_statistics.py` | Paired bootstrap, max-T adjustment and the pass gate |

Each stage reads `configs/common.yaml` plus its own `configs/<stage>.yaml`, reads the outputs of
earlier stages and writes to `outputs/<stage>/`. Each script's header lists its inputs and outputs.

## Repo layout

```
configs/            common.yaml, one YAML per stage, dry_run.yaml
pipelines/          the eight stage scripts (01 to 08)
src/cxr_selection/  shared code: config loading, model, training step, metrics, prompts
scripts/            prepare_dry_run.py (turns samples/ into stage 01 and 02 outputs)
samples/            600 synthetic images (train/val/test) and labels.csv
requirements.txt
```

`data/`, `models/`, `outputs/` and `outputs_dry_run/` are created when you run the pipeline and are
never committed.

## Setup

Python 3.12 (3.13 also works). The steps below go from a fresh clone to a model that is ready to use;
the next sections continue from here.

**1. Clone the repository**

```bash
git clone https://github.com/Schr0Smi1ey/synthetic-cxr-selection.git
cd synthetic-cxr-selection
```

**2. Create a virtual environment**

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell, allow the activate script for this window only, then activate:

```powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

**3. Install the packages.** Install torch first, for your hardware, then the rest:

```bash
# CPU only (enough for the quick run on the samples)
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
# or NVIDIA GPU (the thesis used CUDA 12.8)
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128

pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

With a GPU this should print `2.8.0+cu128 True`. If it prints `False`, reinstall the GPU build:

```bash
pip install --force-reinstall torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
```

**4. Download the models from Hugging Face** (the `hf` command comes with the packages above):

```bash
hf download microsoft/rad-dino --local-dir models/rad-dino                     # stage 03, about 800 MB
hf download stanfordmimi/RoentGen-v2 --local-dir models/roentgen-v2              # stage 02 only (full run)
```

`models/` is ignored by git. For the quick run, only RAD-DINO is needed.

## Data

Real MIMIC-CXR and CheXpert images are not included, because their licenses do not allow sharing them.
To run the full pipeline, download them yourself into `data/`:

- **MIMIC-CXR-JPG** and its reports, from PhysioNet
- **CheXpert** test set, from the Stanford AIMI site

`samples/` holds 600 synthetic images (425 train, 136 validation, 39 test) with their labels in
`samples/labels.csv`. They are only for checking that the pipeline runs.

## Quick run on the samples

**5. Run all stages on the samples.** `CXR_DRY_RUN=1` switches to a small test config and writes to
`outputs_dry_run/`. With a GPU, use `--device cuda` instead of `--device cpu`.

```bash
export CXR_DRY_RUN=1                 # Windows PowerShell: $env:CXR_DRY_RUN=1
python scripts/prepare_dry_run.py
python pipelines/03_embedding.py rad-dino --model-dir models/rad-dino --mimic-root samples
python pipelines/03_embedding.py proxy-train
python pipelines/03_embedding.py proxy-score
python pipelines/04_selection.py
python pipelines/05_training.py --all --device cpu
python pipelines/06_checkpoint_choice.py
python pipelines/07_evaluation.py --device cpu
python pipelines/08_statistics.py
```

## Full run

With the real data under `data/` and a GPU (unset `CXR_DRY_RUN` first: `unset CXR_DRY_RUN`, or in
PowerShell `Remove-Item Env:CXR_DRY_RUN`).

```bash
python pipelines/01_data_prep.py --mimic-index data/mimic/index.csv --mimic-root data/mimic --chexpert-labels data/chexpert/test_labels.csv --chexpert-root data/chexpert/test

python pipelines/02_generation.py prompts --reports-root data/mimic/reports --model-dir models/roentgen-v2
python pipelines/02_generation.py schedule --pool P1
python pipelines/02_generation.py generate --pool P1 --model-dir models/roentgen-v2
python pipelines/02_generation.py finalize --pool P1
python pipelines/02_generation.py schedule --pool P2
python pipelines/02_generation.py generate --pool P2 --model-dir models/roentgen-v2
python pipelines/02_generation.py finalize --pool P2

python pipelines/03_embedding.py rad-dino --model-dir models/rad-dino --mimic-root data/mimic
python pipelines/03_embedding.py proxy-train
python pipelines/03_embedding.py proxy-score

python pipelines/04_selection.py

python pipelines/05_training.py --list                          # all 180 run/seed pairs
python pipelines/05_training.py --run P1_dynamic_A6 --seed 20260  # one run, or --all for every run

python pipelines/06_checkpoint_choice.py
python pipelines/07_evaluation.py
python pipelines/08_statistics.py
```

Generation (02) and training (05) resume from where they stopped. Runs of stage 05 are independent,
so they can be spread over several GPUs or machines.

## Outputs

| Stage | Main outputs under `outputs/` |
|-------|-------------------------------|
| 01 | `01_data_prep/{train,dev,test}/manifest.json` and `images224.npy`, `summary.json` |
| 02 | `02_generation/prompts.csv`; per pool: `schedule.csv`, `images/*.png`, `records.jsonl`, `manifest.json`, `images224.npy` |
| 03 | `03_embedding/{real,P1,P2}_rad_dino.npz`, `real_centroid.npy`, `proxy.pt`, `{P1,P2}_proxy_scores.npz` |
| 04 | `04_selection/{pool}-{arm}.json` (chosen candidate ids), `A2-seed-{seed}.json`, `summary.json` |
| 05 | `05_training/runs/{run}-seed-{seed}/`: `checkpoints/update-XXXX.pt`, `development/update-XXXX.npz`, `trace.jsonl`, `completion.json` |
| 06 | `06_checkpoint_choice/choice.json` (chosen update; 1,250 in the thesis), `checkpoint-scores.csv`, `run-metrics.csv` |
| 07 | `07_evaluation/predictions/*.npz`, `metrics-by-run.json`, `all-runs.csv` (macro AP, AUROC, BCE, Brier, ECE) |
| 08 | `08_statistics/summary.json` (gate result), `contrasts.csv`, `all-runs.csv`, `bootstrap-run-metrics.npz` |
