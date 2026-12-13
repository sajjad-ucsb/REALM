"""
Prepare the Wikipedia Talk Personal Attacks dataset (Wulczyn et al., 2017)
with REAL per-worker annotations for REALM experiments.

Source files (data/wikiattack/, from Figshare article 4054689):
  attack_annotated_comments.tsv  one row per comment (rev_id, text, split)
  attack_annotations.tsv         one row per (rev_id, worker_id) with a
                                 binary 'attack' judgement

Label space (K=2): (a) attack  (b) civil

Gold = per-comment plurality of the binary worker labels (~10 workers per
comment); ties are dropped from gold splits. Worker quality is extremely
heterogeneous: agreement with plurality gold ranges 0.09-1.00 among the
workers with >= 100 annotations (some workers label near-inverted).
Train/dev/test follow the official 'split' column.

Outputs (data/wikiattack/): same file layout as wikitoxicity.
"""

import json
import os
import re
from collections import Counter

import numpy as np
import pandas as pd

ROOT = os.path.join("data", "wikiattack")

CLASSES = ["attack", "civil"]
LETTERS = ["a", "b"]
MAX_WORDS = 180


def clean_text(text):
    text = str(text).replace("NEWLINE_TOKEN", " ").replace("TAB_TOKEN", " ")
    text = re.sub(r"\s+", " ", text).strip()
    words = text.split()
    if len(words) > MAX_WORDS:
        text = " ".join(words[:MAX_WORDS])
    return text


def build_input(text):
    choices = "\n".join(f"({l}) {c}" for l, c in zip(LETTERS, CLASSES))
    return f"{text}\nAnswer Choices:\n{choices}"


def plurality(series):
    vc = series.value_counts()
    top = vc[vc == vc.max()]
    return int(top.index[0]) if len(top) == 1 else None


def main():
    ann = pd.read_csv(os.path.join(ROOT, "attack_annotations.tsv"), sep="\t")
    com = pd.read_csv(os.path.join(ROOT, "attack_annotated_comments.tsv"), sep="\t")
    print(
        f"{len(ann)} annotations, {ann.worker_id.nunique()} workers, "
        f"{len(com)} comments"
    )

    # class index: 0 = attack, 1 = civil
    ann["c2"] = 1 - ann["attack"].astype(int)

    gold = ann.groupby("rev_id")["c2"].agg(plurality)
    n_tied = gold.isna().sum()
    gold = gold.dropna().astype(int)
    print(f"comments with tied plurality (dropped from gold): {n_tied}")

    com = com.set_index("rev_id")
    com["text"] = com["comment"].map(clean_text)

    split_of = com["split"]
    out_name = {"train": "train", "dev": "valid", "test": "test"}
    for split in ["train", "dev", "test"]:
        ids = [r for r in gold.index if split_of.get(r) == split]
        path = os.path.join(ROOT, f"wikiattack_{out_name[split]}.json")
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

    train_ann = ann[ann["rev_id"].map(split_of) == "train"].copy()
    workers = sorted(train_ann["worker_id"].unique())
    worker_to_id = {w: i for i, w in enumerate(workers)}
    rev_ids = sorted(train_ann["rev_id"].unique())
    rev_to_idx = {r: i for i, r in enumerate(rev_ids)}
    print(
        f"\ntrain annotations: {len(train_ann)}, workers: {len(workers)}, "
        f"comments: {len(rev_ids)}"
    )

    ann_path = os.path.join(ROOT, "wikiattack_annotations.json")
    stats = {}
    with open(ann_path, "w") as f:
        for r, w, c in zip(
            train_ann["rev_id"], train_ann["worker_id"], train_ann["c2"]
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
    with open(os.path.join(ROOT, "wikiattack_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print("wrote metadata -> wikiattack_meta.json")

    acc = [s["agree"] / s["with_gold"] for s in stats.values() if s["with_gold"] >= 100]
    print(
        f"\nworker agreement (>=100 annotations, n={len(acc)}): "
        f"min {min(acc):.3f}, p10 {np.percentile(acc,10):.3f}, "
        f"median {np.median(acc):.3f}, max {max(acc):.3f}"
    )


if __name__ == "__main__":
    main()
