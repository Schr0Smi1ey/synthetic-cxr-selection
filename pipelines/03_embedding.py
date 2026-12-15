"""Stage 03: image features and difficulty scores for selection (frozen models, no fitting on candidates).

Steps:
  rad-dino      RAD-DINO class-token features (768-d, unit norm) for real training images and P1/P2 candidates,
                plus the unit-norm real centroid used by A4 and A5
  proxy-train   real-only DenseNet-121 proxy (2,500 updates on the real training cohort only)
  proxy-score   proxy logits and mean binary entropy for every candidate (A6 difficulty)

Outputs (under outputs/03_embedding/):
  real_rad_dino.npz, P1_rad_dino.npz, P2_rad_dino.npz   arrays: ids, raw, normalized
  real_centroid.npy
  proxy.pt, P1_proxy_scores.npz, P2_proxy_scores.npz    arrays: ids, logits, entropy

Example:
  python pipelines/03_embedding.py rad-dino --model-dir models/rad-dino --mimic-root data/mimic
  python pipelines/03_embedding.py proxy-train
  python pipelines/03_embedding.py proxy-score
"""
from pathlib import Path
import argparse
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from cxr_selection.common import load_config, read_json, save_json  # noqa: E402
from cxr_selection.models import classifier, masked_bce, mean_binary_entropy, normalized  # noqa: E402

CONFIG = load_config('03_embedding')
WORK = Path(CONFIG['paths']['work_root'])
OUT = WORK / '03_embedding'
POOLS = ('P1', 'P2')


def deterministic(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def rad_dino(args):
    """FP32, eager attention, official processor (resize 518, centre crop 518, normalize), batches of 8."""
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModel
    deterministic(CONFIG['rad_dino_seed'])
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    processor = AutoImageProcessor.from_pretrained(str(args.model_dir), local_files_only=True, use_fast=False)
    model = AutoModel.from_pretrained(str(args.model_dir), local_files_only=True, attn_implementation='eager')
    model = model.to(device).eval().requires_grad_(False)

    def encode(ids, paths, name):
        raw = []
        with torch.inference_mode():
            for offset in range(0, len(paths), 8):
                tensors = []
                for path in paths[offset:offset + 8]:
                    with Image.open(path) as image:
                        tensors.append(processor(images=image, return_tensors='pt')['pixel_values'][0])
                output = model(pixel_values=torch.stack(tensors).to(device)).last_hidden_state[:, 0, :]
                raw.append(output.cpu().numpy().astype(np.float32))
        raw = np.concatenate(raw)
        unit = raw / np.linalg.norm(raw, axis=1, keepdims=True)
        np.savez(OUT / f'{name}_rad_dino.npz', ids=np.asarray(ids), raw=raw, normalized=unit.astype(np.float32))
        print(f'{name}: {len(ids)} features', flush=True)
        return unit

    OUT.mkdir(parents=True, exist_ok=True)
    real = read_json(WORK / '01_data_prep/train/manifest.json')
    unit = encode([r['id'] for r in real], [Path(args.mimic_root) / r['image_path'] for r in real], 'real')
    centroid = unit.astype(np.float64).mean(axis=0)
    np.save(OUT / 'real_centroid.npy', centroid / np.linalg.norm(centroid))
    for pool in POOLS:
        rows = read_json(WORK / f'02_generation/{pool}/manifest.json')
        folder = WORK / f'02_generation/{pool}/images'
        encode([r['id'] for r in rows], [folder / f"{r['id']}.png" for r in rows], pool)


def proxy_train(args):
    """Real-only proxy: ImageNet init, AdamW, cosine schedule, 32 real images per update, FP32, no augmentation."""
    p = CONFIG['proxy']
    deterministic(p['seed'])
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    rows = read_json(WORK / '01_data_prep/train/manifest.json')
    images = np.load(WORK / '01_data_prep/train/images224.npy', mmap_mode='r')
    labels = np.asarray([r['labels'] for r in rows], np.float32)
    masks = np.asarray([r['mask'] for r in rows], np.float32)
    updates = args.updates or p['updates']
    model = classifier(pretrained=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=p['learning_rate'], weight_decay=p['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=updates, eta_min=p['eta_min'])
    rng = np.random.Generator(np.random.PCG64(p['seed'] + 1))
    draws = []
    while len(draws) < updates * p['batch_size']:  # consecutive shuffled passes over the real cohort
        draws.extend(rng.permutation(len(rows)).tolist())
    draws = np.asarray(draws[:updates * p['batch_size']]).reshape(updates, p['batch_size'])
    model.train()
    for update, chosen in enumerate(draws, 1):
        batch = normalized(np.stack([images[i] for i in chosen])).to(device)
        loss = masked_bce(model(batch), torch.from_numpy(labels[chosen]).to(device), torch.from_numpy(masks[chosen]).to(device))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
        if update % 250 == 0 or update == updates:
            print(f'proxy update {update}/{updates} loss {loss.item():.4f}', flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save({'model': model.state_dict(), 'updates': updates}, OUT / 'proxy.pt')


def proxy_score(args):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = classifier(pretrained=False)
    model.load_state_dict(torch.load(OUT / 'proxy.pt', map_location='cpu')['model'])
    model.to(device).eval().requires_grad_(False)
    for pool in POOLS:
        rows = read_json(WORK / f'02_generation/{pool}/manifest.json')
        images = np.load(WORK / f'02_generation/{pool}/images224.npy', mmap_mode='r')
        logits = []
        with torch.no_grad():
            for offset in range(0, len(rows), 32):
                logits.append(model(normalized(np.asarray(images[offset:offset + 32])).to(device)).cpu().numpy())
        logits = np.concatenate(logits)
        entropy = mean_binary_entropy(logits)
        np.savez(OUT / f'{pool}_proxy_scores.npz', ids=np.asarray([r['id'] for r in rows]), logits=logits, entropy=entropy)
        print(f'{pool}: entropy range {entropy.min():.4f} to {entropy.max():.4f}', flush=True)
    save_json(OUT / 'proxy_summary.json', dict(pools=list(POOLS), fitting_on_candidates=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest='command', required=True)
    r = sub.add_parser('rad-dino')
    r.add_argument('--model-dir', required=True, type=Path, help='local microsoft/rad-dino snapshot')
    r.add_argument('--mimic-root', required=True, type=Path, help='folder that the MIMIC image_path values are relative to')
    t = sub.add_parser('proxy-train')
    t.add_argument('--updates', type=int, default=None, help='override for quick tests (thesis: 2,500)')
    sub.add_parser('proxy-score')
    args = parser.parse_args()
    dict(**{'rad-dino': rad_dino, 'proxy-train': proxy_train, 'proxy-score': proxy_score})[args.command](args)


if __name__ == '__main__':
    main()
