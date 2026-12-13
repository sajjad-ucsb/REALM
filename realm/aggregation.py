"""
Label aggregation baselines for multi-annotator data (shared condition only).

Both functions take parallel lists describing one annotation per entry:
    item_ids:   list[int]  — index of the annotated item
    worker_ids: list[int]  — annotator index (0..W-1)
    label_idxs: list[int]  — class index (0..K-1)

and return dict item_id -> aggregated class index.
"""

import numpy as np
from collections import defaultdict


def majority_vote(item_ids, worker_ids, label_idxs, num_classes, seed=0):
    """Per-item majority vote; ties broken uniformly at random."""
    rng = np.random.RandomState(seed)
    votes = defaultdict(lambda: np.zeros(num_classes, dtype=np.int64))
    for item, label in zip(item_ids, label_idxs):
        votes[item][label] += 1
    out = {}
    for item, counts in votes.items():
        winners = np.flatnonzero(counts == counts.max())
        out[item] = int(rng.choice(winners))
    return out


def dawid_skene(
    item_ids,
    worker_ids,
    label_idxs,
    num_classes,
    max_iter=100,
    tol=1e-6,
    smoothing=0.01,
    seed=0,
):
    """
    Classic Dawid & Skene (1979) EM: per-worker confusion matrices +
    per-item posterior over true classes. Returns MAP label per item.

    Initialized from per-item vote proportions (soft majority vote).
    `smoothing` is a Dirichlet-style pseudo-count that keeps confusion
    matrices and class priors away from exact zeros.
    """
    items = sorted(set(item_ids))
    item_to_idx = {v: i for i, v in enumerate(items)}
    num_items = len(items)
    num_workers = max(worker_ids) + 1
    K = num_classes

    ann_item = np.array([item_to_idx[i] for i in item_ids])
    ann_worker = np.array(worker_ids)
    ann_label = np.array(label_idxs)

    # E-step posterior T[item, k]; init = normalized vote counts
    T = np.zeros((num_items, K))
    np.add.at(T, (ann_item, ann_label), 1.0)
    T /= T.sum(axis=1, keepdims=True)

    prev_ll = -np.inf
    for it in range(max_iter):
        # M-step: class priors and worker confusion matrices pi[w, true, obs]
        class_prior = T.sum(axis=0) + smoothing
        class_prior /= class_prior.sum()

        pi = np.full((num_workers, K, K), smoothing)
        np.add.at(pi, (ann_worker, slice(None), ann_label), T[ann_item])
        pi /= pi.sum(axis=2, keepdims=True)

        # E-step: log-posterior per item
        log_T = np.tile(np.log(class_prior), (num_items, 1))
        np.add.at(log_T, ann_item, np.log(pi[ann_worker, :, ann_label]))

        maximum = log_T.max(axis=1, keepdims=True)
        log_T -= maximum
        T = np.exp(log_T)
        normalizer = T.sum(axis=1, keepdims=True)
        T /= normalizer

        ll = (maximum + np.log(normalizer)).sum()
        if abs(ll - prev_ll) < tol * num_items:
            break
        prev_ll = ll

    map_labels = T.argmax(axis=1)
    return {items[i]: int(map_labels[i]) for i in range(num_items)}
