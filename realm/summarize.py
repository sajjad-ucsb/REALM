"""Aggregate final accuracies by configuration, pairing REALM with noisy SFT."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
from scipy.stats import ttest_rel


def collect(root):
    groups = defaultdict(dict)
    for path in sorted(root.rglob("metrics.json")):
        result = json.loads(path.read_text())
        cfg = result["config"].copy()
        seed = cfg.pop("seed")
        train_seed = cfg.pop("train_seed")
        cfg["training_seed_rule"] = (
            "paired" if train_seed == seed else f"fixed-{train_seed}"
        )
        cfg.pop("save_model")
        for task, score in [
            ("overall", result["test_accuracy"]),
            *result["accuracy"].items(),
        ]:
            if task != "overall" and len(result["accuracy"]) == 1:
                continue
            key = tuple(sorted(dict(cfg, test=task).items()))
            if seed in groups[key]:
                raise ValueError(
                    f"Duplicate seed {seed} in {path}. Supply one results directory per replicate."
                )
            groups[key][seed] = 100 * score
    return groups


def summarize(groups):
    for key, runs in groups.items():
        row = dict(key)
        values = list(runs.values())
        paired = {}
        if row["method"] == "realm":
            reference = dict(row, method="noisy", expertise_lr=None)
            baseline = groups.get(tuple(sorted(reference.items())), {})
            seeds = sorted(runs.keys() & baseline.keys())
            if seeds:
                a, b = [
                    np.array([group[s] for s in seeds]) for group in (runs, baseline)
                ]
                paired = dict(pairs=len(seeds), delta_pp=(a - b).mean())
                if len(seeds) >= 3 and np.ptp(a - b) > 0:
                    paired["paired_t_p"] = ttest_rel(a, b).pvalue
        yield dict(
            row,
            n=len(values),
            mean_pct=np.mean(values),
            sd_pct=np.std(values),
            seeds=" ".join(map(str, sorted(runs))),
            **paired,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path("results"))
    args = parser.parse_args()
    groups = collect(args.root)
    if not groups:
        parser.error(f"No metrics.json files under {args.root}")
    first = [
        "dataset",
        "size",
        "regime",
        "distribution",
        "noise",
        "method",
        "test",
        "n",
        "mean_pct",
        "sd_pct",
        "pairs",
        "delta_pp",
        "paired_t_p",
        "seeds",
    ]
    fields = first + sorted(set(dict(next(iter(groups)))) - set(first))
    writer = csv.DictWriter(sys.stdout, fieldnames=fields)
    writer.writeheader()
    writer.writerows(summarize(groups))


if __name__ == "__main__":
    main()
