"""Stage 01: build the real training cohort, the development set and the external test set.

Outputs (under outputs/01_data_prep/):
  train/manifest.json, train/images224.npy   scarce MIMIC-CXR training cohort (5,375 images)
  dev/manifest.json,   dev/images224.npy     MIMIC-CXR development set (validate split)
  test/manifest.json,  test/images224.npy    CheXpert consensus test cohort (500 studies)
  summary.json                               counts, quotas and checks

MIMIC index CSV columns: image_id, subject_id, study_id, split (train/validate), ViewPosition,
the four label columns (1, 0, -1 or blank) and image_path (relative to --mimic-root).
CheXpert: the official test labels CSV (column Study plus the four labels) and its image folder.

Example:
  python pipelines/01_data_prep.py --mimic-index data/mimic/index.csv --mimic-root data/mimic \
      --chexpert-labels data/chexpert/test_labels.csv --chexpert-root data/chexpert/test
"""
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import csv
import sys

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from cxr_selection.common import LABELS, load_config, load_image224, save_json, stable_rank, targets_and_masks  # noqa: E402

NAMESPACE = 'scarce-real-cohort-v1'


def read_mimic_index(path):
    with open(path, newline='', encoding='utf-8-sig') as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row['ViewPosition'] = row['ViewPosition'].strip().upper()
        for label in LABELS:
            value = str(row[label]).strip()
            value = {'1.0': '1', '0.0': '0', '-1.0': '-1', 'nan': '', 'None': ''}.get(value, value)
            if value not in ('-1', '0', '1', ''):
                raise ValueError(f'Unsupported target value {value!r}')
            row[label] = value
    if len({r['image_id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate image IDs in MIMIC index')
    frontal = [r for r in rows if r['ViewPosition'] in ('AP', 'PA')]
    return [r for r in frontal if r['split'] == 'train'], [r for r in frontal if r['split'] == 'validate']


def stratum(row):
    return tuple(row[label] for label in LABELS) + (row['ViewPosition'],)


def select_cohort(train, target, seed):
    """Label/view-stratified cohort with the smallest per-patient image cap (thesis used 1).

    Quotas: proportional floors, at least one image for every complete-binary label combination,
    then largest remainders with seeded SHA256 ties. With a 4x source pool (21,500 -> 5,375)
    this is exactly the executed quarter-cohort rule.
    """
    rank = lambda value: stable_rank(NAMESPACE, seed, value)  # noqa: E731
    name = lambda key: '|'.join(key)  # noqa: E731
    grouped = defaultdict(list)
    for row in train:
        grouped[stratum(row)].append(row)
    total = len(train)
    if target > total:
        raise ValueError('Target cohort is larger than the source training pool')
    counts = {key: len(values) for key, values in grouped.items()}
    quotas = {key: count * target // total for key, count in counts.items()}
    forced = []
    for pattern in sorted({key[:4] for key in counts if all(v in ('0', '1') for v in key[:4])}):
        keys = [key for key in counts if key[:4] == pattern]
        if not sum(quotas[key] for key in keys):
            chosen = min(keys, key=lambda key: (-counts[key], rank(name(key))))
            quotas[chosen] = 1
            forced.append(name(chosen))
    remaining = target - sum(quotas.values())
    candidates = [key for key in counts if quotas[key] == counts[key] * target // total]
    candidates.sort(key=lambda key: (-(counts[key] * target % total), rank(name(key))))
    if not 0 <= remaining <= len(candidates):
        raise ValueError('Stratum apportionment is infeasible')
    for key in candidates[:remaining]:
        quotas[key] += 1

    # Integral maximum flow: source -> stratum (quota) -> patient (images available) -> sink (cap).
    strata = sorted((key for key in quotas if quotas[key]), key=lambda key: rank(name(key)))
    patients = sorted({row['subject_id'] for row in train}, key=rank)
    patient_nodes = {subject: 1 + len(strata) + i for i, subject in enumerate(patients)}
    sink = 1 + len(strata) + len(patients)
    choices = defaultdict(list)
    for key in strata:
        for row in grouped[key]:
            choices[key, row['subject_id']].append(row)
    rows_, cols_, caps_ = [], [], []
    for node, key in enumerate(strata, 1):
        rows_.append(0); cols_.append(node); caps_.append(quotas[key])  # noqa: E702
        for subject in sorted({r['subject_id'] for r in grouped[key]}, key=rank):
            rows_.append(node); cols_.append(patient_nodes[subject]); caps_.append(len(choices[key, subject]))  # noqa: E702
    largest = max(Counter(row['subject_id'] for row in train).values())
    for cap in range(1, largest + 1):
        graph = csr_matrix((np.array(caps_ + [cap] * len(patients), dtype=np.int64),
                            (rows_ + list(patient_nodes.values()), cols_ + [sink] * len(patients))),
                           shape=(sink + 1, sink + 1))
        graph.sort_indices()
        flow = maximum_flow(graph, 0, sink, method='dinic')
        if int(flow.flow_value) == target:
            break
    else:
        raise ValueError('No per-patient cap satisfies the exact quotas')
    node_patients = {node: subject for subject, node in patient_nodes.items()}
    selected = []
    for node, key in enumerate(strata, 1):
        row_flow = flow.flow.getrow(node)
        for destination, amount in zip(row_flow.indices, row_flow.data):
            if amount > 0 and destination in node_patients:
                options = sorted(choices[key, node_patients[destination]], key=lambda r: rank(r['image_id']))
                selected.extend(options[:int(amount)])
    selected.sort(key=lambda row: (rank(row['image_id']), row['image_id']))
    actual = Counter(map(stratum, selected))
    if len(selected) != target or any(actual[key] != quotas[key] for key in counts):
        raise ValueError('Selected cohort violates size or stratum quotas')
    return selected, dict(per_patient_cap=cap, forced_binary_strata=forced,
                          quotas={name(k): v for k, v in sorted(quotas.items()) if v})


def chexpert_cohort(labels_csv, image_root):
    """One lowest-numbered frontal image per consensus study; labels are complete 0/1."""
    with open(labels_csv, newline='', encoding='utf-8-sig') as handle:
        studies = sorted(csv.DictReader(handle), key=lambda r: r['Study'])
    rows = []
    for study in studies:
        relative = study['Study'].split('/test/', 1)[-1].strip('/')
        frontal = sorted((Path(image_root) / relative).glob('*_frontal.jpg'),
                         key=lambda p: int(p.name.split('_')[0][4:]))
        if not frontal:
            raise FileNotFoundError(f'No frontal image for {study["Study"]}')
        row = {label: study[label] for label in LABELS}
        rows.append(dict(row, image_id=f'{relative}/{frontal[0].name}', subject_id=relative.split('/')[0],
                         study_id=study['Study'], image_path=str(frontal[0]), extra_frontals=len(frontal) - 1))
    if len({r['subject_id'] for r in rows}) != len(rows):
        raise ValueError('CheXpert cohort repeats a patient')
    return rows


def export(rows, folder, image_root, source):
    folder.mkdir(parents=True, exist_ok=True)
    manifest, images = [], []
    for row in rows:
        labels, masks = targets_and_masks(row)
        path = Path(row['image_path'])
        images.append(load_image224(path if path.is_absolute() or image_root is None else Path(image_root) / path))
        manifest.append(dict(id=row['image_id'], subject_id=row['subject_id'], study_id=row['study_id'],
                             view=row.get('ViewPosition', 'frontal'), source=source, image_path=row['image_path'],
                             labels=labels, mask=masks))
    np.save(folder / 'images224.npy', np.stack(images), allow_pickle=False)
    save_json(folder / 'manifest.json', manifest)
    return manifest


def label_summary(manifest):
    labels = np.array([r['labels'] for r in manifest]); masks = np.array([r['mask'] for r in manifest])  # noqa: E702
    return {label: dict(positive=int((labels[:, i] * masks[:, i]).sum()), uncertain_masked=int((1 - masks[:, i]).sum()))
            for i, label in enumerate(LABELS)}


def main():
    config = load_config('01_data_prep')
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--mimic-index', required=True, type=Path)
    parser.add_argument('--mimic-root', required=True, type=Path)
    parser.add_argument('--chexpert-labels', required=True, type=Path)
    parser.add_argument('--chexpert-root', required=True, type=Path)
    parser.add_argument('--target', type=int, default=config['mimic']['real_training_images'],
                        help='training cohort size (thesis: 5,375)')
    parser.add_argument('--out', type=Path, default=Path(config['paths']['work_root']) / '01_data_prep')
    args = parser.parse_args()

    train_pool, dev = read_mimic_index(args.mimic_index)
    cohort, details = select_cohort(train_pool, args.target, config['mimic']['cohort_seed'])
    train_patients = {r['subject_id'] for r in cohort}
    if train_patients & {r['subject_id'] for r in dev}:
        raise ValueError('Training cohort and development set share patients')
    test = chexpert_cohort(args.chexpert_labels, args.chexpert_root)

    train_manifest = export(cohort, args.out / 'train', args.mimic_root, 'real')
    dev_manifest = export(dev, args.out / 'dev', args.mimic_root, 'real')
    test_manifest = export(test, args.out / 'test', None, 'external')
    summary = dict(train=dict(images=len(train_manifest), patients=len(train_patients),
                              views=dict(Counter(r['view'] for r in train_manifest)), labels=label_summary(train_manifest), **details),
                   dev=dict(images=len(dev_manifest), labels=label_summary(dev_manifest)),
                   test=dict(images=len(test_manifest), extra_frontals_excluded=sum(r['extra_frontals'] for r in test),
                             labels=label_summary(test_manifest)))
    save_json(args.out / 'summary.json', summary)
    print(f"train {len(train_manifest)} | dev {len(dev_manifest)} | test {len(test_manifest)} -> {args.out}")


if __name__ == '__main__':
    main()
