"""Stage 08: paired patient + seed bootstrap, centered max-T over the 24 primary contrasts, and the pass gate.

Primary metric: macro AP per run (equal weight per finding), averaged over the 10 seeds.
Primary family (24): A4, A5 and A6 in each pool x weighting set, each versus its matched Random (A3) and
versus the real rebalancing control A2. Other contrasts are reported as exploratory, without adjustment.

Bootstrap: each replicate resamples test patients (all their images together, one draw shared by every
run) and, independently, the 10 seeds (one draw shared by every configuration). Patient draws that leave
any finding without a positive or a negative are redrawn; the run stops if more than 1% are redrawn.
Simultaneous 95% intervals and one-sided adjusted p values come from the max of the centered,
standardized contrast draws.

Pass gate for a selector, within one pool and weighting: versus Random AND versus A2, the simultaneous
lower bound is above 0, the point difference is at least +0.005 AP, and at least 7 of 10 seeds are positive.

Inputs:  outputs/01_data_prep/test/manifest.json, outputs/07_evaluation/{predictions,metrics-by-run.json}
Outputs: outputs/08_statistics/summary.json, contrasts.csv, all-runs.csv, bootstrap-run-metrics.npz

Example:
  python pipelines/08_statistics.py
  python pipelines/08_statistics.py --replicates 200 --allow-partial     # quick dry run
"""
from pathlib import Path
import argparse
import csv
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from cxr_selection.common import load_config, read_json, save_json  # noqa: E402
from cxr_selection.metrics import macro_metrics  # noqa: E402

CONFIG = load_config('08_statistics')
WORK = Path(CONFIG['paths']['work_root'])
OUT = WORK / '08_statistics'
PRIMARY = ('selection_identity', 'selection_vs_rebalancing')


def contrasts(early_a2=None):
    """The planned contrast list, in the locked order. Coefficients sum to zero."""
    rows = []

    def add(name, category, **coefficients):
        rows.append(dict(contrast=name, category=category, coefficients=coefficients))

    for pool in ('P1', 'P2'):
        for weighting in ('uniform', 'dynamic'):
            random = f'{pool}_{weighting}_A3'
            for arm in ('A4', 'A5', 'A6'):
                run = f'{pool}_{weighting}_{arm}'
                add(f'{run}_minus_matched_random', 'selection_identity', **{run: 1, random: -1})
                add(f'{run}_minus_A2', 'selection_vs_rebalancing', **{run: 1, 'A2': -1})
            add(f'{random}_minus_A2', 'random_vs_rebalancing', **{random: 1, 'A2': -1})
        for arm in ('A3', 'A4', 'A5', 'A6'):
            add(f'{pool}_{arm}_dynamic_minus_uniform', 'weighting_effect',
                **{f'{pool}_dynamic_{arm}': 1, f'{pool}_uniform_{arm}': -1})
        for arm in ('A4', 'A5', 'A6'):
            add(f'{pool}_{arm}_selection_by_weighting', 'selection_weighting_interaction',
                **{f'{pool}_dynamic_{arm}': 1, f'{pool}_uniform_{arm}': -1, f'{pool}_dynamic_A3': -1, f'{pool}_uniform_A3': 1})
            add(f'{pool}_dynamic_{arm}_minus_uniform_random', 'combined_method_vs_canonical_random',
                **{f'{pool}_dynamic_{arm}': 1, f'{pool}_uniform_A3': -1})
    for weighting in ('uniform', 'dynamic'):
        for arm in ('A3', 'A4', 'A5', 'A6'):
            add(f'{weighting}_{arm}_P2_minus_P1', 'pool_effect', **{f'P2_{weighting}_{arm}': 1, f'P1_{weighting}_{arm}': -1})
    for arm in ('A3', 'A4', 'A5', 'A6'):
        add(f'{arm}_pool_by_weighting', 'pool_weighting_interaction',
            **{f'P2_dynamic_{arm}': 1, f'P2_uniform_{arm}': -1, f'P1_dynamic_{arm}': -1, f'P1_uniform_{arm}': 1})
    if early_a2:
        for pool in ('P1', 'P2'):
            for weighting in ('uniform', 'dynamic'):
                for arm in ('A3', 'A4', 'A5', 'A6'):
                    run = f'{pool}_{weighting}_{arm}'
                    add(f'{run}_minus_early_A2', 'early_control_sensitivity', **{run: 1, early_a2: -1})
    return rows


def weighted_macro(labels, masks, logits, weights):
    """Macro AP and AUROC for many patient-multiplicity rows at once (one row of `weights` per replicate)."""
    aps, aucs = [], []
    for h in range(labels.shape[1]):
        keep = masks[:, h].astype(bool)
        y, z = labels[keep, h], logits[keep, h]
        order = np.argsort(-z, kind='stable')
        y, z = y[order], z[order]
        ends = np.r_[np.flatnonzero(np.diff(z)), len(z) - 1]
        w = weights[:, keep][:, order]
        tp = np.cumsum(w * y, axis=1)[:, ends]
        mass = np.cumsum(w, axis=1)[:, ends]
        positive = tp[:, -1]
        precision = np.divide(tp, mass, out=np.zeros_like(tp, dtype=float), where=mass > 0)
        aps.append((np.diff(np.c_[np.zeros(len(tp)), tp], axis=1) * precision).sum(axis=1) / positive)
        negative = mass[:, -1] - positive
        tpr = np.c_[np.zeros(len(tp)), tp / positive[:, None]]
        fpr = np.c_[np.zeros(len(tp)), (mass - tp) / negative[:, None]]
        aucs.append((np.diff(fpr, axis=1) * (tpr[:, 1:] + tpr[:, :-1]) / 2).sum(axis=1))
    return np.stack([np.mean(aps, axis=0), np.mean(aucs, axis=0)], axis=1)


def resample(rng, patients, labels, masks, seeds, count, limit=10000):
    unique, inverse = np.unique(patients, return_inverse=True)
    weights, seed_weights, rejected = [], [], 0
    for _ in range(count):
        while True:
            w = np.bincount(rng.integers(0, len(unique), len(unique)), minlength=len(unique))[inverse].astype(float)
            if all((w * masks[:, h] * labels[:, h]).sum() > 0 and (w * masks[:, h] * (1 - labels[:, h])).sum() > 0
                   for h in range(labels.shape[1])):
                break
            rejected += 1
            if rejected > limit:
                raise ValueError('Too many undefined patient resamples')
        weights.append(w)
        seed_weights.append(np.bincount(rng.integers(0, seeds, seeds), minlength=seeds) / seeds)
    return np.asarray(weights), np.asarray(seed_weights), rejected


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, 'w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--replicates', type=int, default=CONFIG['bootstrap_replicates'],
                        help='bootstrap replicates (thesis: 10,000)')
    parser.add_argument('--allow-partial', action='store_true',
                        help='drop contrasts whose runs are missing (dry run only)')
    args = parser.parse_args()
    test = read_json(WORK / '01_data_prep/test/manifest.json')
    ids = np.asarray([r['id'] for r in test])
    patients = np.asarray([r['subject_id'] for r in test])
    labels = np.asarray([r['labels'] for r in test], float)
    masks = np.asarray([r['mask'] for r in test], bool)
    evaluated = read_json(WORK / '07_evaluation/metrics-by-run.json')
    available = {}
    for r in evaluated:
        available.setdefault(r['run'], set()).add(r['seed'])
    seeds = sorted(set.intersection(*available.values())) if args.allow_partial else CONFIG['seeds']
    runs = [run for run in available if set(seeds) <= available[run]]
    early = next((run for run in runs if run.startswith('A2_early')), None)
    family = [c for c in contrasts(early) if set(c['coefficients']) <= set(runs)]
    if not args.allow_partial and len([c for c in family if c['category'] in PRIMARY]) != CONFIG['family']:
        raise SystemExit('Primary family incomplete: all 18 configurations x 10 seeds are needed (or --allow-partial)')
    primary = [i for i, c in enumerate(family) if c['category'] in PRIMARY]
    if not primary:
        raise SystemExit('No primary contrast has all its runs; nothing to test')

    logits, point = [], np.empty((len(runs), len(seeds)))
    for ri, run in enumerate(runs):
        for si, seed in enumerate(seeds):
            with np.load(WORK / f'07_evaluation/predictions/{run}-seed-{seed}.npz', allow_pickle=False) as data:
                if not np.array_equal(data['ids'], ids):
                    raise ValueError(f'{run} seed {seed}: test image order differs from the manifest')
                z = data['logits'].copy()
            logits.append(z)
            point[ri, si] = macro_metrics(labels, masks, z)[0]['AP']
    coefficients = np.zeros((len(family), len(runs)))
    for i, c in enumerate(family):
        for run, value in c['coefficients'].items():
            coefficients[i, runs.index(run)] = value

    replicates = args.replicates
    both = np.empty((replicates, len(runs), 2))
    rng = np.random.default_rng(CONFIG['bootstrap_seed'])
    rejected = 0
    for start in range(0, replicates, 100):
        end = min(start + 100, replicates)
        weights, seed_weights, bad = resample(rng, patients, labels, masks, len(seeds), end - start)
        rejected += bad
        values = np.array([weighted_macro(labels, masks, z, weights) for z in logits])
        values = values.transpose(1, 0, 2).reshape(end - start, len(runs), len(seeds), 2)
        both[start:end] = np.einsum('bcsm,bs->bcm', values, seed_weights)
        print(f'bootstrap {end}/{replicates}', flush=True)
    if rejected / (replicates + rejected) > CONFIG['maximum_invalid_resample_fraction']:
        raise ValueError('Redrawn patient resamples exceed the locked 1% limit')

    boot = both[:, :, 0]
    observed = coefficients @ point.mean(axis=1)
    draws = boot @ coefficients.T
    se = draws.std(axis=0, ddof=1)
    safe = np.where(se > 0, se, 1.0)
    centered = (draws - observed) / safe
    max_abs = np.max(np.abs(centered[:, primary]), axis=1)
    max_one = np.max(centered[:, primary], axis=1)
    critical = float(np.quantile(max_abs, .95))
    rows = []
    for i, c in enumerate(family):
        per_seed = coefficients[i] @ point
        low, high = np.quantile(draws[:, i], [.025, .975])
        row = dict(contrast=c['contrast'], category=c['category'], delta_AP=float(observed[i]),
                   pointwise_CI_low=float(low), pointwise_CI_high=float(high),
                   positive_seeds=int((per_seed > 0).sum()), primary_family=i in primary)
        if i in primary:
            row.update(simultaneous_CI_low=float(observed[i] - critical * se[i]),
                       simultaneous_CI_high=float(observed[i] + critical * se[i]),
                       maxT_adjusted_one_sided_p=float((1 + (max_one >= observed[i] / safe[i]).sum()) / (replicates + 1)))
        rows.append(row)

    rule = CONFIG['pass_rule']
    lookup = {r['contrast']: r for r in rows}
    gates = []
    for run in runs:
        if run[:2] not in ('P1', 'P2') or run.endswith('A3'):
            continue
        required = [lookup.get(f'{run}_minus_matched_random'), lookup.get(f'{run}_minus_A2')]
        if None in required:
            continue
        gates.append(dict(run=run, passed=all(r['simultaneous_CI_low'] > rule['simultaneous_lower_bound_above']
                                              and r['delta_AP'] >= rule['min_point_difference']
                                              and r['positive_seeds'] >= rule['min_positive_seeds'] for r in required),
                          required=[r['contrast'] for r in required]))

    by_run = []
    for ri, run in enumerate(runs):
        mine = [r for r in evaluated if r['run'] == run and r['seed'] in seeds]
        row = dict(run=run, **{m: float(np.mean([r[m] for r in mine]))
                               for m in ('macro_AP', 'macro_AUROC', 'macro_BCE', 'macro_Brier', 'macro_ECE')})
        for mi, name in enumerate(('AP', 'AUROC')):
            low, high = np.quantile(both[:, ri, mi], [.025, .975])
            row.update({f'{name}_CI_low': float(low), f'{name}_CI_high': float(high)})
        by_run.append(row)

    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / 'contrasts.csv', rows)
    write_csv(OUT / 'all-runs.csv', by_run)
    np.savez_compressed(OUT / 'bootstrap-run-metrics.npz', run_AP=boot, run_AUROC=both[:, :, 1], runs=np.asarray(runs))
    passed = [g['run'] for g in gates if g['passed']]
    save_json(OUT / 'summary.json', dict(
        runs=runs, seeds=seeds, patients=int(len(set(patients))), bootstrap_replicates=replicates,
        bootstrap_seed=CONFIG['bootstrap_seed'], redrawn_resamples=rejected, primary_family_size=len(primary),
        simultaneous_critical_value=critical, pass_rule=rule, gates=gates, passed=passed, metrics=by_run, contrasts=rows,
        complete=not args.allow_partial,
        note='Approximate centered max-T paired patient/seed bootstrap, not an exact randomization test.'))
    print(f'{len(passed)}/{len(gates)} selectors pass the gate; critical value {critical:.3f}')


if __name__ == '__main__':
    main()
