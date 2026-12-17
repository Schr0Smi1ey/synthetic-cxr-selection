# Synthetic CXR selection pipeline

## Overview

Code for an undergraduate thesis that asks whether *selecting* synthetic chest X-rays helps a
multilabel classifier more than adding random synthetic images or rebalancing the real data.

A DenseNet-121 learns four findings (Lung Opacity, Atelectasis, Enlarged Cardiomediastinum,
Consolidation) from a scarce MIMIC-CXR training cohort. Each update adds 16 supplemental images to
16 real ones, and the arms differ only in where the supplemental images come from:

| Arm | Supplemental images |
|-----|---------------------|
| A1 | none (a second real stream) |
| A2 | real images rebalanced to the label/view quotas |
| A3 | random synthetic images |
| A4 | synthetic images closest to the real RAD-DINO centroid (centrality) |
| A5 | synthetic images spread out in RAD-DINO space (coverage) |
| A6 | synthetic images a real-only proxy model is least sure about (difficulty) |

Synthetic arms run on two candidate pools (P1, P2), with uniform or dynamic sample weighting.
Every arm fills the same 22 label/view quota cells, 7,875 images per arm. All models are tested
once on held-out CheXpert patients. The configs hold the executed settings of this 7,875-image study.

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

Run the `Set-ExecutionPolicy` line again in every new PowerShell window. The prompt shows `(.venv)` once
the environment is active. All later commands work the same in PowerShell, except step 5's first line.

**3. Install the packages.** Install torch first, for your hardware, then the rest:

```bash
# CPU only (enough for the quick run on the samples)
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
# or NVIDIA GPU (the thesis used CUDA 12.8)
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128

pip install -r requirements.txt
```

**4. Download the models from Hugging Face** (the `hf` command comes with the packages above):

```bash
hf download microsoft/rad-dino --local-dir models/rad-dino                     # stage 03, about 800 MB
hf download stanfordmimi/RoentGen-v2 --local-dir models/roentgen-v2              # stage 02 only (full run)
```

`models/` is ignored by git. For the quick run, only RAD-DINO is needed.

## Data

Real images are not included. MIMIC-CXR and CheXpert are licensed to individual users and may not be
redistributed, and this repository is meant to become public. Get them yourself:

- **MIMIC-CXR-JPG and MIMIC-CXR reports** from PhysioNet (credentialed access and a data use agreement).
  Stage 01 reads an index CSV with the columns `image_id, subject_id, study_id, split, ViewPosition`,
  the four label columns (1, 0, -1 or blank) and `image_path` relative to `--mimic-root`. Build it from
  the official metadata, split and label CSVs.
- **CheXpert** from the Stanford AIMI site: the test labels CSV and its images.

Put them under `data/`, for example `data/mimic/` and `data/chexpert/`.

`samples/` holds 600 synthetic images instead: 300 from P1 and 300 from P2, split like the study into
425 train, 136 validation and 39 test, with the study's label and view mix. `samples/labels.csv` gives
each image's split, pool, view and four labels. They are for checking the pipeline, not for results.

## Quick run on the samples

**5. Run the pipeline end to end on the samples.** A dry run checks that stages 03 to 08 run on CPU
with only `samples/`. Setting `CXR_DRY_RUN=1` applies `configs/dry_run.yaml` (2 seeds, 4 training
updates, 102 images per arm) and writes everything to `outputs_dry_run/`. Run from the repo root, with
the virtual environment active and `models/rad-dino` downloaded (steps 1 to 4).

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

On a 4-core CPU this took about an hour: RAD-DINO about 27 minutes, training the 36 small runs about 26,
the rest a few minutes. With an NVIDIA GPU, write `--device cuda` for 05 and 07 instead; RAD-DINO uses the
GPU on its own. The last line prints how many selectors pass the gate. The numbers mean
nothing here, because the "real" data are synthetic samples and every run is tiny.

## Full run

With the real data under `data/` and a GPU (unset `CXR_DRY_RUN` first: `unset CXR_DRY_RUN`, or in
PowerShell `Remove-Item Env:CXR_DRY_RUN`). In PowerShell, continue a long line with a backtick (`` ` ``)
instead of `\`.

```bash
python pipelines/01_data_prep.py --mimic-index data/mimic/index.csv --mimic-root data/mimic \
    --chexpert-labels data/chexpert/test_labels.csv --chexpert-root data/chexpert/test

python pipelines/02_generation.py prompts --reports-root data/mimic/reports --model-dir models/roentgen-v2
python pipelines/02_generation.py schedule --pool P1
python pipelines/02_generation.py generate --pool P1 --model-dir models/roentgen-v2
python pipelines/02_generation.py finalize --pool P1
# repeat schedule, generate and finalize with --pool P2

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
