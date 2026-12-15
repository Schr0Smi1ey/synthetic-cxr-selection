"""Stage 05: train one DenseNet-121 per arm configuration and seed.

Configurations (18 x 10 seeds = 180 runs in the thesis):
  A1                  real only: second half of each batch is another real stream
  A2                  real rebalancing: second half comes from the A2 list of stage 04
  {P1,P2}_{uniform,dynamic}_{A3,A4,A5,A6}   second half is synthetic images from that arm

Every update uses 16 real images plus 16 supplemental images. For one seed, all configurations share the
same real stream, the same reference stream and the same slot order, so position by position the
supplemental images have identical labels and views across arms; only which image fills a slot differs.

Inputs:  outputs/01_data_prep/{train,dev}, outputs/02_generation/{P1,P2}, outputs/04_selection
Outputs: outputs/05_training/runs/{run}-seed-{seed}/
           checkpoints/update-XXXX.pt   model weights at the retained updates
           development/update-XXXX.npz  development-set logits at the evaluation updates (for stage 06)
           recovery.pt, trace.jsonl, completion.json

Examples:
  python pipelines/05_training.py --list
  python pipelines/05_training.py --run P1_dynamic_A6 --seed 20260
  python pipelines/05_training.py --run A2 --seed 20260 --stop-after 20 --device cpu   # quick check
  python pipelines/05_training.py --all                                               # every run and seed in turn
"""
from collections import Counter
from pathlib import Path
import argparse
import hashlib
import json
import math
import os
import random
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from cxr_selection.common import load_config, read_json, save_json  # noqa: E402
from cxr_selection.models import classifier, normalized  # noqa: E402
from cxr_selection.training import dynamic_weights, outer_step, training_batch  # noqa: E402

CONFIG = load_config('05_training')
SELECTION = load_config('04_selection')
WORK = Path(CONFIG['paths']['work_root'])
OUT = WORK / '05_training'
RUNS = ['A1', 'A2'] + [f'{pool}_{weighting}_{arm}' for pool in ('P1', 'P2') for weighting in ('uniform', 'dynamic')
                       for arm in ('A3', 'A4', 'A5', 'A6')]


def cell(row):
    return ''.join(str(int(v)) for v in row['labels']) + '_' + row['view']


def generator(seed, purpose):
    key = int.from_bytes(hashlib.sha256(f'{seed}|{purpose}'.encode()).digest()[:16], 'little')
    return np.random.Generator(np.random.PCG64(key))


def repeated_permutations(size, count, rng):
    return np.concatenate([rng.permutation(size) for _ in range(math.ceil(count / size))])[:count]


class Images:
    """Look up 224 px uint8 images by id across the real training set and both candidate pools."""

    def __init__(self):
        self.rows, self.arrays, self.where = {}, {}, {}
        sources = {'real': WORK / '01_data_prep/train'}
        sources.update({pool: WORK / f'02_generation/{pool}' for pool in ('P1', 'P2')})
        for name, folder in sources.items():
            if not (folder / 'manifest.json').exists():
                continue
            self.arrays[name] = np.load(folder / 'images224.npy', mmap_mode='r')
            for i, row in enumerate(read_json(folder / 'manifest.json')):
                self.rows[row['id']] = row
                self.where[row['id']] = (name, i)

    def pixels(self, ids):
        return np.stack([self.arrays[self.where[i][0]][self.where[i][1]] for i in ids])

    def targets(self, ids):
        mask = np.asarray([self.rows[i]['mask'] for i in ids], np.float32)
        labels = np.asarray([self.rows[i]['labels'] for i in ids], np.float32)
        return np.where(mask > 0, labels, 0).astype(np.float32), mask


def streams(run, seed, real_ids, updates):
    """Real stream, reference stream and supplemental stream (ids, updates x 16 each)."""
    n = len(real_ids)
    real = np.asarray(real_ids)
    base = repeated_permutations(n, updates * 16, generator(seed, 'base-stream')).reshape(updates, 16)
    rng = np.random.default_rng(730000 + seed)
    references = np.stack([rng.choice(np.setdiff1d(np.arange(n), row), 16, replace=False) for row in base])
    if run == 'A1':
        extra = repeated_permutations(n, updates * 16, np.random.Generator(np.random.PCG64(seed + 730000)))
        return real[base], real[references], real[extra.reshape(updates, 16)]
    selection = WORK / '04_selection'
    if run == 'A2':
        members = read_json(selection / f'A2-seed-{seed}.json')  # already in slot order
    else:
        pool, _, arm = run.split('_')
        name = f'{pool}-{arm}-seed-{seed}.json' if arm == 'A3' else f'{pool}-{arm}.json'
        rows = {row['id']: row for row in read_json(WORK / f'02_generation/{pool}/manifest.json')}
        members = sorted(read_json(selection / name), key=lambda i: (cell(rows[i]), i))
    slots = repeated_permutations(len(members), updates * 16,
                                  generator(seed, 'supplement-slot-stream-v2')).reshape(updates, 16)
    return real[base], real[references], np.asarray(members)[slots]


def deterministic(seed):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def develop(model, development, folder, update, device):
    """Development-set logits (no augmentation, eval mode); training mode is restored afterwards."""
    images, ids = development
    was_training = model.training
    model.eval()
    parts = []
    with torch.inference_mode():
        for start in range(0, len(images), 32):
            parts.append(model(normalized(np.asarray(images[start:start + 32])).to(device)).float().cpu().numpy())
    model.train(was_training)
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / f'update-{update:04d}.npz', ids=np.asarray(ids), logits=np.concatenate(parts))


def train(run, seed, device, stop_after):
    deterministic(seed)
    torch.set_num_threads(4)
    updates = CONFIG['successful_updates']
    stop = stop_after or updates
    output = OUT / 'runs' / f'{run}-seed-{seed}'
    output.mkdir(parents=True, exist_ok=True)
    images = Images()
    real_ids = [row['id'] for row in read_json(WORK / '01_data_prep/train/manifest.json')]
    real, references, supplemental = streams(run, seed, real_ids, updates)
    if run != 'A1':  # same label/view sequence as the matched A2 control, position by position
        _, _, control = streams('A2', seed, real_ids, updates)
        same = [cell(images.rows[a]) == cell(images.rows[b]) for a, b in zip(supplemental.ravel(), control.ravel())]
        if not all(same):
            raise ValueError('Supplemental label/view sequence differs from the A2 control')
    codes = {key: i for i, key in enumerate(sorted({cell(row) for row in images.rows.values()}))}
    dev_rows = read_json(WORK / '01_data_prep/dev/manifest.json')
    development = (np.load(WORK / '01_data_prep/dev/images224.npy', mmap_mode='r'), [r['id'] for r in dev_rows])

    model = classifier(pretrained=True, heads=CONFIG['heads']).to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG['learning_rate'], weight_decay=CONFIG['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CONFIG['scheduler']['T_max'],
                                                           eta_min=CONFIG['scheduler']['eta_min'])
    device = torch.device(device)
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda')
    dynamic = '_dynamic_' in run
    position = skips = 0
    if (output / 'recovery.pt').exists():
        state = torch.load(output / 'recovery.pt', map_location='cpu', weights_only=False)
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        scaler.load_state_dict(state['scaler'])
        position, skips = state['position'], state['skips']
        torch.set_rng_state(state['rng']['torch'])
        np.random.set_state(state['rng']['numpy'])
        random.setstate(state['rng']['python'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state_all(state['rng']['cuda'])
        print(f'{run} seed {seed}: resumed at update {position}', flush=True)

    def save_state():
        torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                        scaler=scaler.state_dict(), position=position, skips=skips,
                        rng=dict(torch=torch.get_rng_state(), numpy=np.random.get_state(), python=random.getstate(),
                                 cuda=torch.cuda.get_rng_state_all() if device.type == 'cuda' else [])),
                   output / 'recovery.tmp')
        (output / 'recovery.tmp').replace(output / 'recovery.pt')

    def milestones():
        if position in CONFIG['evaluation_updates']:
            develop(model, development, output / 'development', position, device)
        if position in CONFIG['retained_checkpoint_updates']:
            (output / 'checkpoints').mkdir(exist_ok=True)
            torch.save(model.state_dict(), output / 'checkpoints' / f'update-{position:04d}.pt')

    if position == 0:
        milestones()
    with open(output / 'trace.jsonl', 'a', encoding='utf-8') as trace:
        while position < stop:
            ids = np.concatenate([real[position], supplemental[position]])
            batch = training_batch(images.pixels(ids), seed, position, CONFIG['augmentation']).to(device)
            y, m = images.targets(ids)
            targets, mask = torch.from_numpy(y).to(device), torch.from_numpy(m).to(device)
            weights = torch.ones(32, device=device)
            if dynamic:
                ry, rm = images.targets(references[position])
                reference = normalized(images.pixels(references[position])).to(device)
                groups = np.asarray([codes[cell(images.rows[i])] for i in supplemental[position]])
                weights = dynamic_weights(model, batch, targets, mask, reference, torch.from_numpy(ry).to(device),
                                          torch.from_numpy(rm).to(device), groups, optimizer.param_groups[0]['lr'],
                                          SELECTION['weighting']['dynamic']['strength'],
                                          tuple(SELECTION['weighting']['dynamic']['clamp']))
            learning_rate = optimizer.param_groups[0]['lr']
            success, loss = outer_step(model, optimizer, scheduler, scaler, batch, targets, mask, weights)
            trace.write(json.dumps(dict(update=position + 1, success=success, loss=loss, learning_rate=learning_rate,
                                        synthetic_weights=weights[16:].tolist() if dynamic else None)) + '\n')
            if not success:
                skips += 1
                continue
            position += 1
            if position % CONFIG['recovery_checkpoint_every'] == 0 or position == stop:
                trace.flush()
                save_state()
            milestones()
            if position % 250 == 0 or position == stop:
                print(f'{run} seed {seed}: update {position}/{stop} loss {loss:.4f}', flush=True)
    save_json(output / 'completion.json', dict(run=run, seed=seed, successful_updates=position, skipped_updates=skips,
                                               complete=position == updates, device=str(device),
                                               supplemental_images=int(len(set(supplemental.ravel().tolist()))),
                                               label_view_cells=len(Counter(cell(images.rows[i]) for i in set(supplemental.ravel())))))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--run', choices=RUNS)
    parser.add_argument('--seed', type=int, choices=CONFIG['seeds'])
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--stop-after', type=int, default=None, help='stop early for a quick check (thesis: full 3,360)')
    parser.add_argument('--list', action='store_true', help='print every run key and exit')
    parser.add_argument('--all', action='store_true', help='train every run and seed one after another')
    args = parser.parse_args()
    if args.list:
        print('\n'.join(f'--run {run} --seed {seed}' for run in RUNS for seed in CONFIG['seeds']))
        return
    if args.all:
        for run in RUNS:
            for seed in CONFIG['seeds']:
                if (OUT / 'runs' / f'{run}-seed-{seed}' / 'completion.json').exists():
                    print(f'{run} seed {seed}: already complete, skipped', flush=True)
                    continue
                train(run, seed, args.device, args.stop_after)
        return
    if args.run is None or args.seed is None:
        parser.error('--run and --seed are required (or use --list or --all)')
    train(args.run, args.seed, args.device, args.stop_after)


if __name__ == '__main__':
    main()
