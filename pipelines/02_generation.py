"""Stage 02: generate the synthetic candidate pools P1 and P2 with the frozen RoentGen-v2 model.

Steps (run in order):
  prompts   build one report-grounded prompt per complete-label training image
  schedule  assign images to prompts, noise seeds and guidance scales for a pool
  generate  render the schedule in batches of 8 (GPU, resumable)
  finalize  technical QC (constant images, exact duplicates) and 224 px candidate arrays

Outputs (under outputs/02_generation/):
  prompts.csv
  P1/schedule.csv, P1/images/*.png, P1/records.jsonl, P1/manifest.json, P1/images224.npy (same for P2)

Example:
  python pipelines/02_generation.py prompts --reports-root data/mimic/reports --model-dir models/roentgen-v2
  python pipelines/02_generation.py schedule --pool P1
  python pipelines/02_generation.py generate --pool P1 --model-dir models/roentgen-v2
  python pipelines/02_generation.py finalize --pool P1
"""
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import csv
import hashlib
import heapq
import io
import json
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from cxr_selection.common import LABELS, load_config, pixels224, read_json, save_json  # noqa: E402
from cxr_selection.prompts import choose_prompt, signature  # noqa: E402

CONFIG = load_config('02_generation')
WORK = Path(CONFIG['paths']['work_root'])
OUT = WORK / '02_generation'


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with open(path, newline='', encoding='utf-8') as handle:
        return list(csv.DictReader(handle))


def noise_seed(namespace, family, replicate):
    digest = hashlib.sha256(f'{namespace}|{family}|{replicate}'.encode()).digest()
    return int.from_bytes(digest[:8], 'big') % (2 ** 63)


def mimic_report(root, subject, study):
    subject, study = str(subject).lstrip('p'), str(study).lstrip('s')
    return Path(root) / 'files' / f'p{subject[:2]}' / f'p{subject}' / f's{study}.txt'


def build_prompts(args):
    from transformers import CLIPTokenizer
    tokenizer = CLIPTokenizer.from_pretrained(str(args.model_dir), subfolder='tokenizer', local_files_only=True)
    cohort = read_json(args.train_manifest)
    rows, skipped = [], Counter()
    for item in cohort:
        values = {label: (str(y) if m else '') for label, y, m in zip(LABELS, item['labels'], item['mask'])}
        bits = signature(values)
        if bits is None:
            skipped['uncertain_label'] += 1
            continue
        path = mimic_report(args.reports_root, item['subject_id'], item['study_id'])
        if not path.is_file():
            skipped['missing_report'] += 1
            continue
        chosen = choose_prompt(path.read_text(encoding='utf-8'), values, item['view'], tokenizer)
        if chosen is None:
            skipped['no_77_token_span'] += 1
            continue
        prompt_sha = hashlib.sha256(chosen['prompt'].encode()).hexdigest()
        rows.append(dict(family=hashlib.sha256(f'{bits}|{prompt_sha}'.encode()).hexdigest(), source_image_id=item['id'],
                         signature=bits, view=item['view'], section=chosen['section'],
                         token_count=chosen['token_count'], prompt=chosen['prompt']))
    write_csv(OUT / 'prompts.csv', rows)
    print(f'{len(rows)} prompts, skipped {dict(skipped)} -> {OUT / "prompts.csv"}')


def cell_targets(pool, scale):
    targets = {cell: n for cell, n in CONFIG['candidate_quota'].items()}
    if scale != 1:
        targets = {cell: max(1, round(n * scale)) for cell, n in targets.items()}
    return targets


def build_schedule(args):
    pool = CONFIG['pools'][args.pool]
    families = defaultdict(list)
    for row in read_csv(OUT / 'prompts.csv'):
        families[f"{row['signature']}_{row['view']}"].append(row['family'])
    cap = CONFIG['family_image_cap']
    jobs, scales = [], [str(s) for s in pool['guidance_scales']]
    totals = Counter()
    for cell, wanted in sorted(cell_targets(args.pool, args.scale).items()):
        available = sorted(set(families.get(cell, [])))
        if len(available) * cap < wanted:
            raise ValueError(f'Not enough prompt families for {cell}: {len(available)} x {cap} < {wanted}')
        heap = [(0, family) for family in available]  # least-used family first
        heapq.heapify(heap)
        records = []
        for _ in range(wanted):
            used, family = heapq.heappop(heap)
            records.append((family, used))
            heapq.heappush(heap, (used + 1, family))
        # Guidance scales: equal thirds per cell, remainders to the globally least-used scale.
        share = {s: wanted // len(scales) for s in scales}
        totals.update(share)
        for _ in range(wanted % len(scales)):
            s = min(scales, key=lambda value: (totals[value], value))
            share[s] += 1
            totals[s] += 1
        records.sort(key=lambda r: hashlib.sha256(f'{r[0]}|{r[1]}|{args.pool}-CFG-assignment'.encode()).digest())
        tickets = []
        while any(share.values()):
            for s in scales:
                if share[s]:
                    tickets.append(s)
                    share[s] -= 1
        for (family, replicate), scale in zip(records, tickets):
            job = f'{args.pool.lower()}-cfg{scale}-f{family[:16]}-a{replicate:03d}'
            jobs.append(dict(job_id=job, family=family, cell=cell, replicate=replicate, guidance_scale=scale,
                             noise_seed=noise_seed(f'{args.pool}-v1', family, replicate)))
    for scale in scales:  # batches of 8 never mix guidance scales
        subset = sorted((j for j in jobs if j['guidance_scale'] == scale),
                        key=lambda j: hashlib.sha256(j['job_id'].encode()).digest())
        for i, job in enumerate(subset):
            job['batch'] = f'cfg{scale}-b{i // CONFIG["batch_size"]:05d}'
    if len({j['noise_seed'] for j in jobs}) != len(jobs):
        raise ValueError('Repeated noise seed')
    write_csv(OUT / args.pool / 'schedule.csv', jobs)
    print(f'{args.pool}: {len(jobs)} jobs, guidance {dict(Counter(j["guidance_scale"] for j in jobs))}')


def generate(args):
    import torch
    from diffusers import StableDiffusionPipeline
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    dtype = torch.float16 if device == 'cuda' else torch.float32
    pipe = StableDiffusionPipeline.from_pretrained(str(args.model_dir), torch_dtype=dtype, use_safetensors=True,
                                                   local_files_only=True).to(device)
    if pipe.scheduler.__class__.__name__ != 'PNDMScheduler':
        raise ValueError('Expected the PNDM scheduler shipped with the model')
    prompts = {row['family']: row['prompt'] for row in read_csv(OUT / 'prompts.csv')}
    folder = OUT / args.pool
    batches = defaultdict(list)
    for job in read_csv(folder / 'schedule.csv'):
        batches[job['batch']].append(job)
    done = set()
    records_path = folder / 'records.jsonl'
    if records_path.exists():
        done = {json.loads(line)['job_id'] for line in records_path.read_text().splitlines() if line}
    (folder / 'images').mkdir(parents=True, exist_ok=True)
    for name in sorted(batches):
        batch = [job for job in batches[name] if job['job_id'] not in done]
        if not batch:
            continue
        generators = [torch.Generator(device='cpu').manual_seed(int(job['noise_seed'])) for job in batch]
        with torch.inference_mode():
            images = pipe(prompt=[prompts[job['family']] for job in batch], generator=generators,
                          guidance_scale=float(batch[0]['guidance_scale']), num_inference_steps=CONFIG['inference_steps'],
                          height=CONFIG['output_size'][0], width=CONFIG['output_size'][1],
                          negative_prompt=CONFIG['negative_prompt'], output_type='pil').images
        with open(records_path, 'a', encoding='utf-8') as log:
            for image, job in zip(images, batch):
                buffer = io.BytesIO()
                image.save(buffer, format='PNG')
                (folder / 'images' / f"{job['job_id']}.png").write_bytes(buffer.getvalue())
                log.write(json.dumps(dict(job_id=job['job_id'], png_sha256=hashlib.sha256(buffer.getvalue()).hexdigest(),
                                          pixel_sha256=hashlib.sha256(image.tobytes()).hexdigest())) + '\n')
        print(f'{args.pool} {name}: {len(batch)} images', flush=True)


def finalize(args):
    """Technical QC, then the 224 px candidate pool used by stages 03-05.

    Automated checks only: constant images and exact pixel duplicates are rejected. In the thesis a
    visual review of every image followed; rejected images were regenerated with new seeds.
    """
    folder = OUT / args.pool
    jobs = read_csv(folder / 'schedule.csv')
    seen, manifest, images, rejected = set(), [], [], Counter()
    for job in jobs:
        path = folder / 'images' / f"{job['job_id']}.png"
        if not path.is_file():
            rejected['missing'] += 1
            continue
        with Image.open(path) as image:
            image.load()
            if all(low == high for low, high in image.getextrema()):
                rejected['constant'] += 1
                continue
            digest = hashlib.sha256(image.tobytes()).hexdigest()
            if digest in seen:
                rejected['exact_duplicate'] += 1
                continue
            seen.add(digest)
            images.append(pixels224(image))
        bits, view = job['cell'].split('_')
        manifest.append(dict(id=job['job_id'], family=job['family'], source='synthetic', pool=args.pool,
                             guidance_scale=int(job['guidance_scale']), view=view,
                             labels=[int(b) for b in bits], mask=[1, 1, 1, 1]))
    np.save(folder / 'images224.npy', np.stack(images), allow_pickle=False)
    save_json(folder / 'manifest.json', manifest)
    print(f'{args.pool}: {len(manifest)} candidates kept, rejected {dict(rejected)}')


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prompts')
    p.add_argument('--reports-root', required=True, type=Path, help='MIMIC-CXR reports folder (contains files/)')
    p.add_argument('--model-dir', required=True, type=Path, help='local RoentGen-v2 snapshot (for its tokenizer)')
    p.add_argument('--train-manifest', type=Path, default=WORK / '01_data_prep/train/manifest.json')
    for name in ('schedule', 'generate', 'finalize'):
        s = sub.add_parser(name)
        s.add_argument('--pool', required=True, choices=sorted(CONFIG['pools']))
        if name == 'schedule':
            s.add_argument('--scale', type=float, default=1.0, help='fraction of the full pool (for quick tests)')
        if name == 'generate':
            s.add_argument('--model-dir', required=True, type=Path)
    args = parser.parse_args()
    dict(prompts=build_prompts, schedule=build_schedule, generate=generate, finalize=finalize)[args.command](args)


if __name__ == '__main__':
    main()
