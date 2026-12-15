"""Stage 04: choose which images go into each arm, under the same label/view quotas and family cap.

Arms (every arm fills exactly the same 22 label/view quota cells, 7,875 images in total):
  A2  real rebalancing: fully observed real images resampled to the quotas (one draw per seed, reuse <= 3)
  A3  random: random candidates within each cell (one draw per seed)
  A4  centrality: smallest cosine distance to the real RAD-DINO centroid
  A5  coverage: greedy farthest-point sampling, starting from the most central candidate
  A6  difficulty: highest mean binary entropy of the real-only proxy
A3-A6 are chosen separately for P1 and P2, with at most `family_cap` images from one prompt family.
A1 (real only) needs no selection.

Inputs:  outputs/01_data_prep/train, outputs/02_generation/{P1,P2}, outputs/03_embedding
Outputs: outputs/04_selection/{pool}-{arm}.json (sorted candidate ids), A2-seed-{seed}.json (real ids in slot order),
         summary.json

Example:
  python pipelines/04_selection.py
"""
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import hashlib
import math
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from cxr_selection.common import load_config, read_json, save_json  # noqa: E402

CONFIG = load_config('04_selection')
WORK = Path(CONFIG['paths']['work_root'])
OUT = WORK / '04_selection'
POOLS = ('P1', 'P2')


def cell(row):
    return ''.join(str(int(v)) for v in row['labels']) + '_' + row['view']


def generator(seed, purpose):
    key = int.from_bytes(hashlib.sha256(f'{seed}|{purpose}'.encode()).digest()[:16], 'little')
    return np.random.Generator(np.random.PCG64(key))


def repeated_permutations(size, count, rng):
    return np.concatenate([rng.permutation(size) for _ in range(math.ceil(count / size))])[:count]


def capped(order, families, quota, cap):
    """Walk a ranked order and keep the first `quota` items, skipping families already at the cap."""
    selected, count = [], Counter()
    for index in order:
        family = families[int(index)]
        if count[family] < cap:
            selected.append(int(index))
            count[family] += 1
            if len(selected) == quota:
                return selected
    raise ValueError('Not enough candidates under the family cap')


def coverage(features, families, quota, initial, cap):
    """Greedy farthest-point sampling in float64; a family leaves the pool once it reaches the cap."""
    minimum = torch.full((len(features),), torch.inf, dtype=torch.float64)
    squared = (features * features).sum(dim=1)
    members = defaultdict(list)
    for index, family in enumerate(families):
        members[family].append(index)
    chosen, counts = [], Counter()
    available = torch.ones(len(features), dtype=torch.bool)
    current = initial
    for step in range(quota):
        chosen.append(current)
        distance = (squared + squared[current] - 2 * (features @ features[current])).clamp_min(0)
        minimum = torch.minimum(minimum, distance)
        available[current] = False
        counts[families[current]] += 1
        if counts[families[current]] == cap:
            available[members[families[current]]] = False
        if step + 1 < quota:
            current = int(torch.argmax(minimum.masked_fill(~available, -1)))
    return chosen


def random_order(size, quota, seed, stratum, families, cap):
    signature, view = stratum.split('_')
    key = int.from_bytes(hashlib.sha256(f'A3|{seed}|{signature}|{view}'.encode()).digest()[:16], 'big')
    rng = np.random.Generator(np.random.PCG64(key))
    selected = rng.choice(size, quota, replace=False).tolist()
    if max(Counter(families[i] for i in selected).values()) <= cap:
        return selected
    return capped(rng.permutation(size), families, quota, cap)


def rebalancing(real, quota, seed, reuse_cap):
    """A2: resample fully observed real images to the quotas; returned in sorted-cell slot order."""
    groups = defaultdict(list)
    for row in sorted(real, key=lambda r: r['id']):
        if all(row['mask']):
            groups[cell(row)].append(row['id'])
    chosen = []
    for key, count in sorted(quota.items()):
        candidates = groups[key]
        if not candidates:
            raise ValueError(f'No fully observed real image in cell {key}')
        draws = repeated_permutations(len(candidates), count, generator(seed, 'A2-membership-v2|' + key.replace('_', '|')))
        chosen.extend(candidates[i] for i in draws)
    if max(Counter(chosen).values()) > reuse_cap:
        raise ValueError('A2 reuses a real image more often than allowed')
    return chosen


def load_by_id(path, field):
    with np.load(path, allow_pickle=False) as data:
        return dict(zip(data['ids'].tolist(), data[field]))


def check(name, rows, quota, cap):
    if len({r['id'] for r in rows}) != len(rows) or len(rows) != sum(quota.values()):
        raise ValueError(f'{name}: wrong size or repeated image')
    if Counter(map(cell, rows)) != Counter(quota):
        raise ValueError(f'{name}: quota mismatch')
    if max(Counter(r['family'] for r in rows).values()) > cap:
        raise ValueError(f'{name}: family cap exceeded')


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--quota-scale', type=float, default=None,
                        help='shrink every quota cell (rounded, at least 1) for quick tests; thesis uses the full quotas')
    args = parser.parse_args()
    quota = dict(CONFIG['selected_quota'])
    if args.quota_scale:
        quota = {key: max(1, round(count * args.quota_scale)) for key, count in quota.items()}
    cap, seeds = CONFIG['family_cap'], CONFIG['seeds']
    OUT.mkdir(parents=True, exist_ok=True)

    real = read_json(WORK / '01_data_prep/train/manifest.json')
    for seed in seeds:
        save_json(OUT / f'A2-seed-{seed}.json', rebalancing(real, quota, seed, CONFIG['A2_reuse_cap']))
    centroid = np.load(WORK / '03_embedding/real_centroid.npy').astype(np.float64)

    summary = dict(per_arm=sum(quota.values()), family_cap=cap, A2_reuse_cap=CONFIG['A2_reuse_cap'], files={})
    for pool in POOLS:
        rows = read_json(WORK / f'02_generation/{pool}/manifest.json')
        features = load_by_id(WORK / f'03_embedding/{pool}_rad_dino.npz', 'normalized')
        entropy = load_by_id(WORK / f'03_embedding/{pool}_proxy_scores.npz', 'entropy')
        by_cell = defaultdict(list)
        for i, row in enumerate(rows):
            by_cell[cell(row)].append(i)
        arms = {f'A3-seed-{seed}': [] for seed in seeds}
        arms.update(A4=[], A5=[], A6=[])
        for stratum, count in sorted(quota.items()):
            indices = sorted(by_cell[stratum], key=lambda i: rows[i]['id'])
            families = [rows[i]['family'] for i in indices]
            vectors = np.stack([features[rows[i]['id']] for i in indices]).astype(np.float64)
            distance = 1 - vectors @ centroid
            central = sorted(range(len(indices)), key=lambda i: (distance[i], i))
            arms['A4'].extend(indices[i] for i in capped(central, families, count, cap))
            chosen = coverage(torch.from_numpy(vectors), families, count, central[0], cap)
            arms['A5'].extend(indices[i] for i in chosen)
            for seed in seeds:
                arms[f'A3-seed-{seed}'].extend(indices[i] for i in random_order(len(indices), count, seed, stratum, families, cap))
            difficult = sorted(range(len(indices)), key=lambda i: (-float(entropy[rows[indices[i]]['id']]), i))
            arms['A6'].extend(indices[i] for i in capped(difficult, families, count, cap))
        for name, selected in arms.items():
            chosen = [rows[i] for i in selected]
            check(f'{pool}-{name}', chosen, quota, cap)
            save_json(OUT / f'{pool}-{name}.json', sorted(r['id'] for r in chosen))
            summary['files'][f'{pool}-{name}.json'] = len(chosen)
        print(pool, 'arms:', ', '.join(sorted(arms)), flush=True)
    save_json(OUT / 'summary.json', summary)


if __name__ == '__main__':
    main()
