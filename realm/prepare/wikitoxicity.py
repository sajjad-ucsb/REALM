"""
Prepare the Wikipedia Talk Toxicity dataset (Wulczyn et al., 2017) with REAL
per-worker annotations for REALM experiments.

Source files (data/wikitoxicity/, from Figshare article 4563973):
  toxicity_annotated_comments.tsv  one row per comment (rev_id, text, split)
  toxicity_annotations.tsv         one row per (rev_id, worker_id) with
                                   toxicity_score in {-2,-1,0,1,2}

Label space (K=3): sign of toxicity_score
  (a) toxic    score < 0
  (b) neutral  score = 0
  (c) healthy  score > 0

Gold = per-comment plurality of the 3-class worker labels (~10 workers per
comment); comments with a tied plurality are dropped from gold splits.
Train/dev/test follow the official 'split' column.

Outputs (data/wikitoxicity/):
  wikitoxicity_train.json        gold train examples (oracle upper bound)
  wikitoxicity_valid.json        gold dev examples
  wikitoxicity_test.json         gold test examples (evaluation target)
  wikitoxicity_annotations.json  per-worker train annotations
  wikitoxicity_meta.json         num_annotators and agreement stats
"""

import json
import os
import re
from collections import Counter

import numpy as np
import pandas as pd

ROOT = os.path.join("data", "wikitoxicity")

CLASSES = ["toxic", "neutral", "healthy"]
LETTERS = ["a", "b", "c"]
MAX_WORDS = 180  # truncate very long comments (p90 is ~150 words)


def clean_text(text):
    text = text.replace("NEWLINE_TOKEN", " ").replace("TAB_TOKEN", " ")
    text = re.sub(r"\s+", " ", text).strip()
    words = text.split()
    if len(words) > MAX_WORDS:
        text = " ".join(words[:MAX_WORDS])
    return text


def build_input(text):
    choices = "\n".join(f"({l}) {c}" for l, c in zip(LETTERS, CLASSES))
    return f"{text}\nAnswer Choices:\n{choices}"


def plurality(series):
    """Return the plurality class index, or None on a tie."""
    vc = series.value_counts()
    top = vc[vc == vc.max()]
    return int(top.index[0]) if len(top) == 1 else None


def main():
    ann = pd.read_csv(os.path.join(ROOT, "toxicity_annotations.tsv"), sep="\t")
    com = pd.read_csv(os.path.join(ROOT, "toxicity_annotated_comments.tsv"), sep="\t")
    print(
        f"{len(ann)} annotations, {ann.worker_id.nunique()} workers, "
        f"{len(com)} comments"
    )

    # 3-class label: 0=toxic, 1=neutral, 2=healthy
    ann["c3"] = np.sign(ann["toxicity_score"]).astype(int) + 1

    gold = ann.groupby("rev_id")["c3"].agg(plurality)
    n_tied = gold.isna().sum()
    gold = gold.dropna().astype(int)
    print(f"comments with tied plurality (dropped from gold): {n_tied}")

    com = com.set_index("rev_id")
    com["text"] = com["comment"].map(clean_text)

    # ------------------------------------------------------------------ #
    # Gold splits                                                          #
    # ------------------------------------------------------------------ #
    split_of = com["split"]
    out_name = {"train": "train", "dev": "valid", "test": "test"}
    gold_ids = {}
    for split in ["train", "dev", "test"]:
        ids = [r for r in gold.index if split_of.get(r) == split]
        gold_ids[split] = set(ids)
        path = os.path.join(ROOT, f"wikitoxicity_{out_name[split]}.json")
        with open(path, "w") as f:
            for r in ids:
                f.write(
                    json.dumps(
                        {
                            "input": build_input(com.loc[r, "text"]),
                            "label": LETTERS[gold.loc[r]],
                        }
                    )
                    + "\n"
                )
        dist = Counter(gold.loc[r] for r in ids)
        print(
            f"[{split}] {len(ids)} examples -> {path}  "
            f'dist={{{", ".join(f"{CLASSES[k]}:{v}" for k, v in sorted(dist.items()))}}}'
        )

    # ------------------------------------------------------------------ #
    # Per-worker annotations on TRAIN comments                             #
    # ------------------------------------------------------------------ #
    train_ann = ann[ann["rev_id"].map(split_of) == "train"].copy()
    # keep annotations of tied comments too (they are valid training signal);
    # true_label is '' where gold is undefined
    workers = sorted(train_ann["worker_id"].unique())
    worker_to_id = {w: i for i, w in enumerate(workers)}
    rev_ids = sorted(train_ann["rev_id"].unique())
    rev_to_idx = {r: i for i, r in enumerate(rev_ids)}
    print(
        f"\ntrain annotations: {len(train_ann)}, workers: {len(workers)}, "
        f"comments: {len(rev_ids)}"
    )

    ann_path = os.path.join(ROOT, "wikitoxicity_annotations.json")
    stats = {}
    with open(ann_path, "w") as f:
        for r, w, c in zip(
            train_ann["rev_id"], train_ann["worker_id"], train_ann["c3"]
        ):
            aid = worker_to_id[w]
            g = gold.get(r)
            true_letter = LETTERS[g] if g is not None else ""
            f.write(
                json.dumps(
                    {
                        "input": build_input(com.loc[r, "text"]),
                        "label": LETTERS[c],
                        "annotator_id": aid,
                        "true_label": true_letter,
                        "original_idx": rev_to_idx[r],
                    }
                )
                + "\n"
            )
            s = stats.setdefault(aid, {"n": 0, "agree": 0, "with_gold": 0})
            s["n"] += 1
            if true_letter:
                s["with_gold"] += 1
                s["agree"] += int(LETTERS[c] == true_letter)
    print(f"wrote {len(train_ann)} annotations -> {ann_path}")

    agree_all = sum(s["agree"] for s in stats.values())
    with_gold_all = sum(s["with_gold"] for s in stats.values())
    print(
        f"overall worker agreement with plurality gold: "
        f"{agree_all / with_gold_all:.4f}"
    )

    meta = {
        "num_annotators": len(workers),
        "num_train_comments": len(rev_ids),
        "num_annotations": len(train_ann),
        "classes": CLASSES,
        "letters": LETTERS,
        "annotator_gold_agreement": {
            str(a): {
                "num_annotations": s["n"],
                "agreement_with_gold": (
                    (s["agree"] / s["with_gold"]) if s["with_gold"] else None
                ),
            }
            for a, s in sorted(stats.items())
        },
    }
    with open(os.path.join(ROOT, "wikitoxicity_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print("wrote metadata -> wikitoxicity_meta.json")

    acc = [s["agree"] / s["with_gold"] for s in stats.values() if s["with_gold"] >= 100]
    print(
        f"\nworker agreement (>=100 annotations, n={len(acc)}): "
        f"min {min(acc):.3f}, median {np.median(acc):.3f}, max {max(acc):.3f}"
    )


if __name__ == "__main__":
    main()
