"""Turn the bundled synthetic samples into stage 01 and 02 outputs, so stages 03-08 can run without real data.

Mapping (dry run only; set CXR_DRY_RUN=1 so everything is written under outputs_dry_run/):
  samples/train  -> stand-in real training cohort AND the P1/P2 candidate pools (by each image's pool)
  samples/val    -> stand-in development set
  samples/test   -> stand-in external test set
Every sample image is synthetic, so none of the numbers from a dry run mean anything clinically.

Example (PowerShell):  $env:CXR_DRY_RUN=1; python scripts/prepare_dry_run.py
Example (bash):        CXR_DRY_RUN=1 python scripts/prepare_dry_run.py
"""
from pathlib import Path
import csv
import shutil
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from cxr_selection.common import LABELS, REPO, load_config, load_image224, save_json  # noqa: E402

CONFIG = load_config('01_data_prep')
if not CONFIG.get('dry_run'):
    raise SystemExit('Set CXR_DRY_RUN=1 first, so the dry run cannot mix with real outputs')
WORK = Path(CONFIG['paths']['work_root'])
SAMPLES = REPO / 'samples'


def row(sample, source):
    labels = [int(sample[label]) for label in LABELS]
    return dict(id=Path(sample['image']).stem, subject_id=Path(sample['image']).stem, study_id=Path(sample['image']).stem,
                view=sample['view'], source=source, image_path=sample['image'], labels=labels, mask=[1, 1, 1, 1])


def write(folder, rows):
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / 'images224.npy', np.stack([load_image224(SAMPLES / r['image_path']) for r in rows]), allow_pickle=False)
    save_json(folder / 'manifest.json', rows)


def main():
    with open(SAMPLES / 'labels.csv', newline='', encoding='utf-8') as handle:
        samples = list(csv.DictReader(handle))
    split = {name: [s for s in samples if s['split'] == name] for name in ('train', 'val', 'test')}
    write(WORK / '01_data_prep/train', [row(s, 'real') for s in split['train']])
    write(WORK / '01_data_prep/dev', [row(s, 'real') for s in split['val']])
    write(WORK / '01_data_prep/test', [row(s, 'external') for s in split['test']])
    for pool in ('P1', 'P2'):
        chosen = [s for s in split['train'] if s['pool'] == pool]
        rows = [dict(row(s, 'synthetic'), family=Path(s['image']).stem, pool=pool) for s in chosen]
        write(WORK / f'02_generation/{pool}', rows)
        (WORK / f'02_generation/{pool}/images').mkdir(exist_ok=True)
        for s, r in zip(chosen, rows):
            shutil.copyfile(SAMPLES / s['image'], WORK / f'02_generation/{pool}/images/{r["id"]}.png')
    print(f"dry-run inputs written to {WORK}: train {len(split['train'])}, dev {len(split['val'])}, "
          f"test {len(split['test'])}, P1/P2 pools from the train split")


if __name__ == '__main__':
    main()
