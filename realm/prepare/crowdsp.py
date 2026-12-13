"""
Prepare the Rodrigues et al. crowd-labeled Sentiment Polarity (SP) dataset
for REALM experiments — the classic learning-from-crowds benchmark.

Source (data/crowdsp/, from the Logic-LNCL mirror of Rodrigues'
mturk-datasets):
  mturk_answers.csv  27,746 AMT judgements: WorkerId, Input.id,
                     Input.original_sentence, Input.true_sent, Answer.sent
  test_answer.csv    5,789 held-out sentences with gold labels

RT movie-review sentences, K=2: (a) negative  (b) positive.
203 workers, ~5.5 labels per sentence, worker accuracy vs gold 0.20-0.98.
Gold train labels come with the dataset (website ratings, not worker votes),
so annotator agreement here is measured against true gold.

The 4,999 crowd-labeled sentences form the train split; 10% of the test
file is split off as validation.

Outputs (data/crowdsp/): same file layout as the other real datasets.
"""

import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.join("data", "crowdsp")

CLASSES = ["negative", "positive"]
LETTERS = ["a", "b"]
# train file uses 'neg'/'pos'; the held-out test file uses 0/1 directly
LABEL_OF = {"neg": 0, "pos": 1, 0: 0, 1: 1, "0": 0, "1": 1}


def build_input(text):
    text = " ".join(str(text).split())
    choices = "\n".join(f"({l}) {c}" for l, c in zip(LETTERS, CLASSES))
    return f"{text}\nAnswer Choices:\n{choices}"


def main():
    df = pd.read_csv(os.path.join(ROOT, "mturk_answers.csv"))
    test = pd.read_csv(os.path.join(ROOT, "test_answer.csv"))
    print(
        f"{len(df)} annotations, {df.WorkerId.nunique()} workers, "
        f'{df["Input.id"].nunique()} train sentences, {len(test)} test'
    )

    # ---- gold train split (true_sent comes with the data) ---------------- #
    items = (
        df.groupby("Input.id")
        .agg(
            text=("Input.original_sentence", "first"), gold=("Input.true_sent", "first")
        )
        .reset_index()
    )
    item_ids = sorted(items["Input.id"])
    idx_of = {i: k for k, i in enumerate(item_ids)}
    items = items.set_index("Input.id").loc[item_ids].reset_index()

    with open(os.path.join(ROOT, "crowdsp_train.json"), "w") as f:
        for _, r in items.iterrows():
            f.write(
                json.dumps(
                    {
                        "input": build_input(r["text"]),
                        "label": LETTERS[LABEL_OF[r["gold"]]],
                    }
                )
                + "\n"
            )
    print(
        f"[train] {len(items)} examples, "
        f"dist={items['gold'].value_counts().to_dict()}"
    )

    # ---- valid/test from the held-out file ------------------------------- #
    rng = np.random.RandomState(0)
    perm = rng.permutation(len(test))
    n_valid = len(test) // 10
    splits = {"valid": test.iloc[perm[:n_valid]], "test": test.iloc[perm[n_valid:]]}
    for name, part in splits.items():
        with open(os.path.join(ROOT, f"crowdsp_{name}.json"), "w") as f:
            for _, r in part.iterrows():
                f.write(
                    json.dumps(
                        {
                            "input": build_input(r["Input.original_sentence"]),
                            "label": LETTERS[LABEL_OF[r["Input.true_sent"]]],
                        }
                    )
                    + "\n"
                )
        print(f"[{name}] {len(part)} examples")

    # ---- per-worker annotations ------------------------------------------ #
    workers = sorted(df["WorkerId"].unique())
    worker_to_id = {w: i for i, w in enumerate(workers)}
    stats = {}
    with open(os.path.join(ROOT, "crowdsp_annotations.json"), "w") as f:
        for _, r in df.iterrows():
            aid = worker_to_id[r["WorkerId"]]
            lab = LABEL_OF[r["Answer.sent"]]
            g = LABEL_OF[r["Input.true_sent"]]
            f.write(
                json.dumps(
                    {
                        "input": build_input(r["Input.original_sentence"]),
                        "label": LETTERS[lab],
                        "annotator_id": aid,
                        "true_label": LETTERS[g],
                        "original_idx": idx_of[r["Input.id"]],
                    }
                )
                + "\n"
            )
            s = stats.setdefault(aid, {"n": 0, "agree": 0, "with_gold": 0})
            s["n"] += 1
            s["with_gold"] += 1
            s["agree"] += int(lab == g)
    print(f"wrote {len(df)} annotations")

    meta = {
        "num_annotators": len(workers),
        "num_train_comments": len(items),
        "num_annotations": len(df),
        "classes": CLASSES,
        "letters": LETTERS,
        "annotator_gold_agreement": {
            str(a): {
                "num_annotations": s["n"],
                "agreement_with_gold": s["agree"] / s["with_gold"],
            }
            for a, s in sorted(stats.items())
        },
    }
    with open(os.path.join(ROOT, "crowdsp_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print("wrote metadata -> crowdsp_meta.json")

    acc = [s["agree"] / s["with_gold"] for s in stats.values() if s["n"] >= 20]
    print(
        f"worker agreement (>=20 annotations, n={len(acc)}): "
        f"min {min(acc):.3f}, p10 {np.percentile(acc,10):.3f}, "
        f"median {np.median(acc):.3f}, max {max(acc):.3f}"
    )


if __name__ == "__main__":
    main()
