"""Stage 06: choose one common checkpoint update for every arm, using MIMIC development data only.

Rule (as executed): for each retained non-initial update, average the development macro AP over all
18 configurations and 10 seeds with equal weight; keep the update with the highest mean, the earliest
update on ties. External (CheXpert) data is never read here. In the thesis this choice (update 1,250)
was made after the development curves existed, which the report discloses.

Inputs:  outputs/01_data_prep/dev/manifest.json, outputs/05_training/runs/*/development/update-XXXX.npz
Outputs: outputs/06_checkpoint_choice/checkpoint-scores.csv   mean AP/AUROC/BCE/Brier per update
         outputs/06_checkpoint_choice/run-metrics.csv         every run, seed and update
         outputs/06_checkpoint_choice/choice.json             chosen update, sensitivity, checkpoint paths

Example:
  python pipelines/06_checkpoint_choice.py
  python pipelines/06_checkpoint_choice.py --allow-partial      # dry run with only some runs trained
"""
from pathlib import Path
import argparse
import csv
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from cxr_selection.common import load_config, read_json, save_json  # noqa: E402
from cxr_selection.metrics import METRICS, macro_metrics  # noqa: E402

CONFIG = load_config('06_checkpoint_choice')
TRAINING = load_config('05_training')
WORK = Path(CONFIG['paths']['work_root'])
RUNS_DIR = WORK / '05_training/runs'
OUT = WORK / '06_checkpoint_choice'
RUNS = ['A1', 'A2'] + [f'{pool}_{weighting}_{arm}' for pool in ('P1', 'P2') for weighting in ('uniform', 'dynamic')
                       for arm in ('A3', 'A4', 'A5', 'A6')]


def best(updates, score):
    """Highest score; the earliest update wins ties."""
    return max(updates, key=lambda u: (score(u), -u))


def write_csv(path, rows):
    with open(path, 'w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--allow-partial', action='store_true',
                        help='use whichever runs and updates exist (the thesis requires all 18 x 10 runs)')
    args = parser.parse_args()
    dev = read_json(WORK / '01_data_prep/dev/manifest.json')
    ids = [r['id'] for r in dev]
    labels = np.asarray([r['labels'] for r in dev], np.float64)
    masks = np.asarray([r['mask'] for r in dev], np.float64)
    labels = np.where(masks > 0, labels, 0)
    candidates = [u for u in TRAINING['retained_checkpoint_updates'] if u > 0]

    metrics, rows = {}, []
    for run in RUNS:
        for seed in CONFIG['seeds']:
            for update in candidates:
                path = RUNS_DIR / f'{run}-seed-{seed}' / 'development' / f'update-{update:04d}.npz'
                if not path.exists():
                    if args.allow_partial:
                        continue
                    raise FileNotFoundError(f'{path} is missing (use --allow-partial for a dry run)')
                with np.load(path, allow_pickle=False) as data:
                    if data['ids'].tolist() != ids:
                        raise ValueError(f'{path}: development image order differs from the manifest')
                    macro, _ = macro_metrics(labels, masks, data['logits'])
                metrics[run, seed, update] = macro
                rows.append(dict(run=run, seed=seed, update=update, **{f'macro_{m}': macro[m] for m in METRICS}))
    if not rows:
        raise SystemExit('No development predictions found; run stage 05 first')

    # Equal weight per (configuration, seed): only pairs that exist at every candidate update are used.
    pairs = sorted({(run, seed) for run, seed, _ in metrics})
    updates = [u for u in candidates if all((run, seed, u) in metrics for run, seed in pairs)]
    if not updates:
        raise SystemExit('No update is available for every trained run')

    def score(update, metric='AP', keep=None):
        chosen = [p for p in pairs if keep is None or keep(p)]
        return float(np.mean([metrics[run, seed, update][metric] for run, seed in chosen]))

    chosen = best(updates, score)
    seeds = sorted({seed for _, seed in pairs})
    summary = [dict(update=u, **{f'mean_{m}': score(u, m) for m in METRICS}) for u in updates]
    sensitivity = dict(
        leave_one_seed_out=[best(updates, lambda u, s=s: score(u, keep=lambda p: p[1] != s)) for s in seeds],
        synthetic_arms_only=best(updates, lambda u: score(u, keep=lambda p: p[0] not in ('A1', 'A2'))),
        random_arms_only=best(updates, lambda u: score(u, keep=lambda p: p[0].endswith('_A3'))),
        best_update_per_configuration={run: best(updates, lambda u, r=run: score(u, keep=lambda p: p[0] == r))
                                       for run in sorted({run for run, _ in pairs})})
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / 'run-metrics.csv', rows)
    write_csv(OUT / 'checkpoint-scores.csv', summary)
    complete = len(pairs) == len(RUNS) * len(CONFIG['seeds']) and updates == candidates
    save_json(OUT / 'choice.json', dict(
        chosen_update=chosen, thesis_chosen_update=CONFIG['chosen_update'], complete_grid=complete,
        configurations=len({run for run, _ in pairs}), seeds=seeds, candidate_updates=updates, rule=CONFIG['rule'],
        sensitivity=sensitivity,
        checkpoints={f'{run}-seed-{seed}': str(RUNS_DIR / f'{run}-seed-{seed}' / 'checkpoints' / f'update-{chosen:04d}.pt')
                     for run, seed in pairs}))
    print(f'chosen update {chosen} (thesis: {CONFIG["chosen_update"]}); '
          f'{len(pairs)} runs, {"complete" if complete else "PARTIAL"} grid')


if __name__ == '__main__':
    main()
