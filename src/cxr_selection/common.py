"""Configuration, hashing and image helpers shared by all pipeline stages."""
from pathlib import Path
import hashlib
import json
import os

import numpy as np
import yaml
from PIL import Image, ImageOps

REPO = Path(__file__).resolve().parents[2]
LABELS = ('Lung Opacity', 'Atelectasis', 'Enlarged Cardiomediastinum', 'Consolidation')


def merge(base, extra):
    """Recursively overwrite base with extra. Nested dicts are merged unless they set `_replace: true`."""
    for key, value in extra.items():
        if isinstance(value, dict) and value.get('_replace'):
            base[key] = {k: v for k, v in value.items() if k != '_replace'}
        elif isinstance(value, dict) and isinstance(base.get(key), dict):
            merge(base[key], value)
        else:
            base[key] = value
    return base


def load_config(stage):
    """Merge configs/common.yaml with the stage file, e.g. load_config('01_data_prep').

    With the environment variable CXR_DRY_RUN=1, the matching sections of configs/dry_run.yaml are
    applied on top (a small, fast run on the bundled samples; never used for thesis results).
    """
    with open(REPO / 'configs' / 'common.yaml', encoding='utf-8') as handle:
        config = yaml.safe_load(handle)
    with open(REPO / 'configs' / f'{stage}.yaml', encoding='utf-8') as handle:
        config.update(yaml.safe_load(handle))
    if os.environ.get('CXR_DRY_RUN') == '1':
        with open(REPO / 'configs' / 'dry_run.yaml', encoding='utf-8') as handle:
            overlay = yaml.safe_load(handle)
        merge(config, overlay.get('common', {}))
        merge(config, overlay.get(stage, {}))
        config['dry_run'] = True
    return config


def stable_rank(namespace, seed, value):
    """Deterministic, platform-independent ordering key (SHA256 of namespace|seed|value)."""
    return hashlib.sha256(f'{namespace}|{seed}|{value}'.encode('utf-8')).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def pixels224(image, size=224):
    """Grayscale, symmetric zero-pad to square (odd pixel right/bottom), bilinear resize."""
    gray = image.convert('L')
    width, height = gray.size
    side = max(width, height)
    left, top = (side - width) // 2, (side - height) // 2
    padded = ImageOps.expand(gray, (left, top, side - width - left, side - height - top), fill=0)
    return np.asarray(padded.resize((size, size), Image.Resampling.BILINEAR), dtype=np.uint8)


def load_image224(path, size=224):
    with Image.open(path) as image:
        return pixels224(image, size)


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def targets_and_masks(row):
    """Labels as 0/1 with a mask; uncertain (-1) or blank targets are masked out."""
    labels, masks = [], []
    for label in LABELS:
        value = str(row[label]).strip()
        if value in ('0', '1', '0.0', '1.0'):
            labels.append(int(float(value)))
            masks.append(1)
        elif value in ('-1', '-1.0', '', 'nan', 'None'):
            labels.append(0)
            masks.append(0)
        else:
            raise ValueError(f'Unsupported target value {value!r} for {label}')
    return labels, masks
