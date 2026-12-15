"""Per-finding and macro metrics on masked multilabel predictions (AP, AUROC, Brier, BCE).

Weights are per-image multiplicities, so a patient bootstrap can reuse the same functions.
"""
import numpy as np

METRICS = ('AP', 'AUROC', 'Brier', 'BCE')


def binary_metrics(labels, logits, weights=None):
    y = np.asarray(labels, dtype=np.float64)
    z = np.asarray(logits, dtype=np.float64)
    w = np.ones(len(y)) if weights is None else np.asarray(weights, dtype=np.float64)
    keep = w > 0
    y, z, w = y[keep], z[keep], w[keep]
    total = float(w.sum())
    positive = float(np.dot(w, y))
    negative = total - positive
    result = dict(AP=None, AUROC=None, Brier=None, BCE=None, observed=total, positive=positive)
    if total == 0:
        return result
    order = np.argsort(-z, kind='stable')
    yy, zz, ww = y[order], z[order], w[order]
    ends = np.r_[np.flatnonzero(np.diff(zz)), len(zz) - 1]  # tied scores form one threshold
    tp = np.cumsum(yy * ww)[ends]
    mass = np.cumsum(ww)[ends]
    if positive > 0:
        result['AP'] = float(np.sum(np.diff(np.r_[0., tp]) * (tp / mass)) / positive)
    if positive > 0 and negative > 0:
        tpr = np.r_[0., tp / positive]
        fpr = np.r_[0., (mass - tp) / negative]
        result['AUROC'] = float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))
    probability = np.exp(-np.logaddexp(0., -z))
    result['Brier'] = float(np.average((probability - y) ** 2, weights=w))
    result['BCE'] = float(np.average(np.logaddexp(0., z) - y * z, weights=w))
    return result


def macro_metrics(labels, masks, logits, weights=None):
    """Equal-weight mean over the four findings, each on its observed (unmasked) images only.

    A macro value is None if any finding lacks it (never averaged over a smaller subset).
    """
    labels, masks, logits = np.asarray(labels), np.asarray(masks).astype(bool), np.asarray(logits)
    weights = np.ones(len(labels)) if weights is None else np.asarray(weights, dtype=np.float64)
    heads = [binary_metrics(labels[masks[:, h], h], logits[masks[:, h], h], weights[masks[:, h]])
             for h in range(labels.shape[1])]
    macro = {name: None if any(head[name] is None for head in heads) else float(np.mean([head[name] for head in heads]))
             for name in METRICS}
    return macro, heads


def reliability(labels, masks, logits, bins=15):
    """Per finding: equal-width ECE over `bins` probability bins plus the bin counts and rates."""
    probability = np.exp(-np.logaddexp(0., -np.asarray(logits)))  # same precision as the logits, as executed
    output = []
    for h in range(probability.shape[1]):
        keep = np.asarray(masks)[:, h].astype(bool)
        p, y = probability[keep, h], np.asarray(labels)[keep, h]
        index = np.minimum((p * bins).astype(int), bins - 1)
        ece, rows = 0., []
        for b in range(bins):
            chosen = index == b
            n = int(chosen.sum())
            confidence = float(p[chosen].mean()) if n else None
            rate = float(y[chosen].mean()) if n else None
            if n:
                ece += n / len(y) * abs(confidence - rate)
            rows.append(dict(bin=b, count=n, mean_probability=confidence, positive_fraction=rate))
        output.append(dict(ECE=ece, bins=rows))
    return output
