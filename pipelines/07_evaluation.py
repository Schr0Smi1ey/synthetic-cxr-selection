"""Stage 07: score every trained run once on the external CheXpert test cohort.

Each run is evaluated at the common checkpoint chosen in stage 06 (thesis: update 1,250). Inference is
FP32, eval mode, no augmentation, batches of 32. With early-control sensitivity on, A1 and A2 are also
scored at their own best development update (thesis: 500 and 250); these 20 extra runs are reported
as sensitivity only. No model is fitted or recalibrated on the test data.

Inputs:  outputs/01_data_prep/test, outputs/05_training/runs/*/checkpoints, outputs/06_checkpoint_choice/choice.json
Outputs: outputs/07_evaluation/predictions/{run}-seed-{seed}.npz   test logits (ids, logits)
         outputs/07_evaluation/metrics-by-run.json                  per-finding metrics and reliability bins
         outputs/07_evaluation/all-runs.csv                         mean macro AP/AUROC/BCE/Brier/ECE per configuration

Example:
  python pipelines/07_evaluation.py
  python pipelines/07_evaluation.py --allow-partial      # dry run with only some runs trained
"""
from pathlib import Path
import argparse
import csv
import os
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from cxr_selection.common import LABELS, load_config, read_json, save_json  # noqa: E402
from cxr_selection.metrics import macro_metrics, reliability  # noqa: E402
from cxr_selection.models import classifier, normalized  # noqa: E402

CONFIG = load_config('07_evaluation')
WORK = Path(CONFIG['paths']['work_root'])
RUNS_DIR = WORK / '05_training/runs'
OUT = WORK / '07_evaluation'
RUNS = ['A1', 'A2'] + [f'{pool}_{weighting}_{arm}' for pool in ('P1', 'P2') for weighting in ('uniform', 'dynamic')
                       for arm in ('A3', 'A4', 'A5', 'A6')]
SUMMARY = ('macro_AP', 'macro_AUROC', 'macro_BCE', 'macro_Brier', 'macro_ECE')


def deterministic():
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def predict(model, images, device, batch_size):
    model.eval()
    parts = []
    with torch.inference_mode():
        for start in range(0, len(images), batch_size):
            parts.append(model(normalized(np.asarray(images[start:start + batch_size])).to(device)).float().cpu().numpy())
    logits = np.concatenate(parts)
    if not np.isfinite(logits).all():
        raise FloatingPointError('Nonfinite test logits')
    return logits


def plan(choice):
    """(name, training run, update) for the primary runs and the early-stopped control sensitivity runs."""
    jobs = [(run, run, choice['chosen_update']) for run in RUNS]
    if CONFIG['early_control_sensitivity']:
        best = choice['sensitivity']['best_update_per_configuration']
        jobs += [(f'{run}_early{best[run]}', run, best[run]) for run in ('A1', 'A2')
                 if run in best and best[run] != choice['chosen_update']]
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--allow-partial', action='store_true', help='skip runs without a checkpoint (dry run only)')
    args = parser.parse_args()
    deterministic()
    choice = read_json(WORK / '06_checkpoint_choice/choice.json')
    if choice['chosen_update'] != CONFIG['checkpoint_update']:
        print(f"note: stage 06 chose update {choice['chosen_update']}; the thesis used {CONFIG['checkpoint_update']}")
    test = read_json(WORK / '01_data_prep/test/manifest.json')
    ids = np.asarray([r['id'] for r in test])
    labels = np.asarray([r['labels'] for r in test], np.float64)
    masks = np.asarray([r['mask'] for r in test], np.float64)
    images = np.load(WORK / '01_data_prep/test/images224.npy', mmap_mode='r')
    model = classifier(pretrained=False, heads=len(LABELS)).to(args.device)

    (OUT / 'predictions').mkdir(parents=True, exist_ok=True)
    results = []
    for name, run, update in plan(choice):
        for seed in CONFIG['seeds']:
            checkpoint = RUNS_DIR / f'{run}-seed-{seed}' / 'checkpoints' / f'update-{update:04d}.pt'
            if not checkpoint.exists():
                if args.allow_partial:
                    continue
                raise FileNotFoundError(f'{checkpoint} is missing (use --allow-partial for a dry run)')
            model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True), strict=True)
            logits = predict(model, images, args.device, CONFIG['batch_size'])
            np.savez_compressed(OUT / 'predictions' / f'{name}-seed-{seed}.npz', ids=ids, logits=logits)
            macro, heads = macro_metrics(labels, masks, logits)
            calibration = reliability(labels, masks, logits, CONFIG['ece_bins'])
            for label, head, bins in zip(LABELS, heads, calibration):
                head.update(name=label, **bins)
            results.append(dict(run=name, seed=seed, update=update, sensitivity_only=name != run,
                                **{f'macro_{m}': v for m, v in macro.items()},
                                macro_ECE=float(np.mean([b['ECE'] for b in calibration])), per_finding=heads))
            print(f'{name} seed {seed}: macro AP {macro["AP"]}', flush=True)
    if not results:
        raise SystemExit('No checkpoints found; run stages 05 and 06 first')
    save_json(OUT / 'metrics-by-run.json', results)

    rows = []
    for name in dict.fromkeys(r['run'] for r in results):
        mine = [r for r in results if r['run'] == name]
        rows.append(dict(run=name, update=mine[0]['update'], seeds=len(mine), sensitivity_only=mine[0]['sensitivity_only'],
                         **{m: float(np.mean([r[m] for r in mine])) for m in SUMMARY}))
    with open(OUT / 'all-runs.csv', 'w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'{len(results)} test evaluations written to {OUT}')


if __name__ == '__main__':
    main()
