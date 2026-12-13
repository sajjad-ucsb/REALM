"""Shared and sparse annotation protocols for single and joint training."""

import json
import random
from pathlib import Path

import numpy as np
from datasets import Dataset

from .aggregation import majority_vote, dawid_skene

MULTI = ("arc", "obqa", "riddle")
# K, maximum tokenized input length
TASKS = dict(
    arc=(4, 200),
    obqa=(4, 100),
    piqa=(2, 100),
    riddle=(5, 100),
    pubmedqa=(3, 500),
    wikiattack=(2, 256),
    wikitoxicity=(3, 256),
    crowdsp=(2, 96),
    goemotions=(7, 128),
)
# contrast m, sparse expertise LR, shared expertise LR
CROWD = dict(
    wikiattack=(150, 0.1, 0.1),
    wikitoxicity=(150, 0.1, 0.01),
    crowdsp=(20, 0.01, 0.005),
    goemotions=(10, 0.01, 0.01),
)
AGGREGATORS = {"mv": majority_vote, "ds": dawid_skene}


def expertise(distribution, workers=3, joint=False):
    """Rows are annotators, columns are tasks, in MULTI order for joint runs."""
    if distribution == "D1":
        values = [0.9] + [0.1] * (workers - 1)
    elif distribution == "D2":
        values = [0.9] * (workers - 1) + [0.1]
    else:
        values = np.linspace(0.9, 0.1, workers).tolist()
    if not joint:
        return [[v] for v in values]
    if distribution == "D2":
        return [[0.1 if i == j else 0.9 for j in range(3)] for i in range(3)]
    return [[values[(j - i) % 3] for j in range(3)] for i in range(3)]


def simulate(tasks, matrix, seed, regime, noise):
    """Keep the original separate RNG streams and example traversal order."""
    rng = random.Random(seed)
    asymmetric = np.random.RandomState(seed)
    rows = []
    n = len(matrix)
    for task, (name, items) in enumerate(tasks.items()):
        k = TASKS[name][0]
        choices = list("abcdefg"[:k])
        if regime == "sparse":
            indices = list(range(len(items)))
            np.random.RandomState(seed + task).shuffle(indices)
            pairs = ((i, w) for w in range(n) for i in indices[w::n])
        else:
            pairs = ((i, w) for i in range(len(items)) for w in range(n))
        for i, w in pairs:
            gold = items[i]["label"]
            y = gold
            if rng.random() >= matrix[w][task]:
                t = choices.index(gold)
                if noise == "uniform":
                    y = rng.choice([c for c in choices if c != gold])
                elif noise == "asymmetric":
                    weights = np.ones(k)
                    weights[t] = 0
                    weights[(t + 1) % k] = 4
                    y = str(asymmetric.choice(choices, p=weights / weights.sum()))
                else:
                    # Appendix A's offset can wrap back to gold when K divides w+1.
                    y = choices[(t + w + 1) % k]
            rows.append(
                dict(
                    input=items[i]["input"],
                    label=y,
                    annotator_id=w,
                    task=task,
                    original_idx=i,
                )
            )
    return Dataset.from_list(rows).shuffle(seed=seed)


def read_rows(root, name, split):
    path = root / name / f"{name}_{split}.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run python -m realm.prepare {name}")
    with path.open() as f:
        for line in f:
            yield json.loads(line)


def crowd_rows(root, name, seed, regime):
    """Select contrast-m workers using training agreements only."""
    meta = json.loads((root / name / f"{name}_meta.json").read_text())
    eligible = sorted(
        (a["agreement_with_gold"], int(w))
        for w, a in meta["annotator_gold_agreement"].items()
        if a["num_annotations"] >= 100 and a["agreement_with_gold"] is not None
    )
    m = CROWD[name][0]
    if len(eligible) < 2 * m:
        raise ValueError(f"Insufficient eligible workers for contrast-{m}")
    selected = {w for _, w in eligible[:m] + eligible[-m:]}
    rows = []
    by_item = {}
    for row in read_rows(root, name, "annotations"):
        if row["annotator_id"] in selected:
            row.pop("true_label")
            row["task"] = 0
            by_item.setdefault(row["original_idx"], []).append(len(rows))
            rows.append(row)
    if regime == "sparse":
        rng = np.random.RandomState(seed)
        rows = [
            rows[i] for i in sorted(rng.choice(group) for group in by_item.values())
        ]
    return Dataset.from_list(rows).shuffle(seed=seed), meta["num_annotators"]


def aggregate(data, method, k, seed, protocol):
    items = data["original_idx"]
    labels = ["abcdefg".index(c) for c in data["label"]]
    kwargs = {}
    if method == "ds" and protocol == "original":
        # The research code's convergence check always stopped after two iterations.
        kwargs["max_iter"] = 2
    votes = AGGREGATORS[method](
        items, data["annotator_id"], labels, k, seed=seed, **kwargs
    )
    texts = dict(zip(items, data["input"]))
    return Dataset.from_list(
        [dict(input=texts[i], label="abcdefg"[votes[i]], task=0) for i in sorted(votes)]
    ).shuffle(seed=seed)


def load(args, root=Path("data")):
    """Return train rows, gold test sets, number of workers and simulation matrix."""
    names = MULTI if args.dataset == "multi" else (args.dataset,)
    tests = {n: Dataset.from_list(list(read_rows(root, n, "test"))) for n in names}
    matrix = None
    workers = args.workers
    if args.dataset in CROWD and args.method != "oracle":
        train, workers = crowd_rows(root, args.dataset, args.seed, args.regime)
    else:
        tasks = {n: list(read_rows(root, n, "train")) for n in names}
        if args.method == "oracle":
            train = Dataset.from_list(
                [
                    dict(**x, task=i)
                    for i, rows in enumerate(tasks.values())
                    for x in rows
                ]
            )
            if len(tasks) > 1:
                train = train.shuffle(seed=args.seed)
        else:
            matrix = expertise(args.distribution, workers, len(tasks) > 1)
            train = simulate(tasks, matrix, args.seed, args.regime, args.noise)
    if args.method in AGGREGATORS:
        train = aggregate(
            train, args.method, TASKS[args.dataset][0], args.seed, args.protocol
        )
    return train, tests, workers, matrix
