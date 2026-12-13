"""
Prepare the GoEmotions real-annotator dataset for REALM experiments.

Pipeline:
  1. Load the 3 raw CSVs (one row per (comment, rater), 82 identified raters).
  2. Map each rater annotation to the Ekman-7 label space
     (anger, disgust, fear, joy, sadness, surprise, neutral).
     Drop annotations flagged `example_very_unclear` or mapping to zero or
     more than one Ekman group.
  3. Load the official agreement-filtered splits (train/dev/test) for gold
     consensus labels, mapped to Ekman-7 the same way (single-group only).
  4. Restrict raw annotations to comments in the official TRAIN split so the
     real-annotation training data never overlaps dev/test.
  5. Remap rater_id to contiguous 0..N-1 annotator ids.

Outputs (in data/goemotions/):
  goemotions_train.json        gold-label train examples (oracle upper bound)
  goemotions_valid.json        gold-label dev examples
  goemotions_test.json         gold-label test examples (evaluation target)
  goemotions_annotations.json  per-rater train annotations:
                               input, label (letter), annotator_id,
                               true_label (gold letter or '' if unavailable),
                               original_idx (train-comment index)
  goemotions_meta.json         num_annotators, rater_id mapping, per-rater
                               agreement-with-gold stats, class counts
"""

import json
import os
from collections import Counter, defaultdict

import pandas as pd

ROOT = os.path.join("data", "goemotions")
RAW_DIR = os.path.join(ROOT, "raw")
OFFICIAL_DIR = os.path.join(ROOT, "official")

EKMAN_CLASSES = ["anger", "disgust", "fear", "joy", "sadness", "surprise", "neutral"]
LETTERS = ["a", "b", "c", "d", "e", "f", "g"]


def load_ekman_mapping():
    with open(os.path.join(OFFICIAL_DIR, "ekman_mapping.json")) as f:
        mapping = json.load(f)
    emotion_to_group = {}
    for group, emotions in mapping.items():
        for e in emotions:
            emotion_to_group[e] = group
    emotion_to_group["neutral"] = "neutral"
    return emotion_to_group


def load_emotion_list():
    with open(os.path.join(OFFICIAL_DIR, "emotions.txt")) as f:
        return [line.strip() for line in f if line.strip()]


def emotions_to_single_ekman(emotions, emotion_to_group):
    """Map a set of raw emotion names to a single Ekman-7 class, or None."""
    groups = {emotion_to_group[e] for e in emotions}
    if len(groups) == 1:
        return next(iter(groups))
    return None


def build_input(text):
    choices = "\n".join(f"({l}) {c}" for l, c in zip(LETTERS, EKMAN_CLASSES))
    return f"{text}\nAnswer Choices:\n{choices}"


def load_official_split(name, emotion_list, emotion_to_group):
    """Returns dict comment_id -> (text, ekman_letter). Single-group rows only."""
    path = os.path.join(OFFICIAL_DIR, f"{name}.tsv")
    out = {}
    n_total, n_kept = 0, 0
    with open(path) as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) != 3:
                continue
            text, label_str, cid = parts
            n_total += 1
            emotions = [emotion_list[int(i)] for i in label_str.split(",")]
            group = emotions_to_single_ekman(emotions, emotion_to_group)
            if group is None:
                continue
            out[cid] = (text, LETTERS[EKMAN_CLASSES.index(group)])
            n_kept += 1
    print(f"[{name}] {n_kept}/{n_total} examples map to a single Ekman-7 class")
    return out


def main():
    emotion_to_group = load_ekman_mapping()
    emotion_list = load_emotion_list()

    gold = {
        name: load_official_split(name, emotion_list, emotion_to_group)
        for name in ["train", "dev", "test"]
    }

    # ------------------------------------------------------------------ #
    # Raw per-rater annotations                                           #
    # ------------------------------------------------------------------ #
    frames = [
        pd.read_csv(os.path.join(RAW_DIR, f"goemotions_{i}.csv")) for i in (1, 2, 3)
    ]
    raw = pd.concat(frames, ignore_index=True)
    print(
        f"\nRaw annotations: {len(raw)} rows, "
        f'{raw["id"].nunique()} unique comments, '
        f'{raw["rater_id"].nunique()} raters'
    )

    train_ids = set(gold["train"].keys())

    n_unclear, n_multi, n_empty, n_not_train = 0, 0, 0, 0
    records = []  # (comment_id, rater_id, ekman_letter)
    emotion_cols = [c for c in raw.columns if c in emotion_to_group]

    ann_matrix = raw[emotion_cols].values.astype(bool)
    ids = raw["id"].values
    raters = raw["rater_id"].values
    unclear = raw["example_very_unclear"].values.astype(bool)

    for row_idx in range(len(raw)):
        cid = ids[row_idx]
        if cid not in train_ids:
            n_not_train += 1
            continue
        if unclear[row_idx]:
            n_unclear += 1
            continue
        selected = [
            emotion_cols[j] for j in range(len(emotion_cols)) if ann_matrix[row_idx, j]
        ]
        if not selected:
            n_empty += 1
            continue
        group = emotions_to_single_ekman(selected, emotion_to_group)
        if group is None:
            n_multi += 1
            continue
        records.append((cid, int(raters[row_idx]), LETTERS[EKMAN_CLASSES.index(group)]))

    print(f"\nFiltering (train-split comments only):")
    print(f"  dropped, not in official train split: {n_not_train}")
    print(f"  dropped, example_very_unclear:        {n_unclear}")
    print(f"  dropped, no emotion selected:         {n_empty}")
    print(f"  dropped, maps to >1 Ekman group:      {n_multi}")
    print(f"  kept annotations:                     {len(records)}")

    # Contiguous annotator ids, sorted by original rater_id for reproducibility
    rater_ids = sorted({r for _, r, _ in records})
    rater_to_annotator = {r: i for i, r in enumerate(rater_ids)}
    print(f"  raters remaining: {len(rater_ids)}")

    # Comment index (original_idx) over train comments that have >=1 annotation
    annotated_cids = sorted({cid for cid, _, _ in records})
    cid_to_idx = {cid: i for i, cid in enumerate(annotated_cids)}
    print(f"  train comments with >=1 kept annotation: {len(annotated_cids)}")

    per_comment = Counter(cid for cid, _, _ in records)
    cov = Counter(per_comment.values())
    print(f"  annotations-per-comment distribution: " f"{dict(sorted(cov.items()))}")

    # ------------------------------------------------------------------ #
    # Write gold-label splits (oracle train / valid / test)               #
    # ------------------------------------------------------------------ #
    os.makedirs(ROOT, exist_ok=True)

    def write_gold(split_name, out_name):
        path = os.path.join(ROOT, f"goemotions_{out_name}.json")
        n = 0
        with open(path, "w") as f:
            for cid, (text, letter) in gold[split_name].items():
                f.write(
                    json.dumps({"input": build_input(text), "label": letter}) + "\n"
                )
                n += 1
        print(f"  wrote {n} examples -> {path}")

    print("\nGold splits:")
    write_gold("train", "train")
    write_gold("dev", "valid")
    write_gold("test", "test")

    # ------------------------------------------------------------------ #
    # Write per-rater annotation file                                     #
    # ------------------------------------------------------------------ #
    ann_path = os.path.join(ROOT, "goemotions_annotations.json")
    label_counts = Counter()
    rater_stats = defaultdict(lambda: {"n": 0, "agree_gold": 0, "with_gold": 0})
    with open(ann_path, "w") as f:
        for cid, rater, letter in records:
            text, gold_letter = gold["train"][cid]
            annotator_id = rater_to_annotator[rater]
            f.write(
                json.dumps(
                    {
                        "input": build_input(text),
                        "label": letter,
                        "annotator_id": annotator_id,
                        "true_label": gold_letter,
                        "original_idx": cid_to_idx[cid],
                    }
                )
                + "\n"
            )
            label_counts[letter] += 1
            s = rater_stats[annotator_id]
            s["n"] += 1
            s["with_gold"] += 1
            s["agree_gold"] += int(letter == gold_letter)
    print(f"\nWrote {len(records)} annotations -> {ann_path}")
    print(f"Label distribution (letters {LETTERS} = {EKMAN_CLASSES}):")
    total = sum(label_counts.values())
    for l, c in zip(LETTERS, EKMAN_CLASSES):
        print(f"  ({l}) {c:9s}: {label_counts[l]:7d} ({label_counts[l]/total:.3f})")

    overall_agree = sum(s["agree_gold"] for s in rater_stats.values()) / total
    print(f"\nOverall rater agreement with gold consensus: {overall_agree:.3f}")

    meta = {
        "num_annotators": len(rater_ids),
        "num_train_comments": len(annotated_cids),
        "num_annotations": len(records),
        "ekman_classes": EKMAN_CLASSES,
        "letters": LETTERS,
        "rater_id_to_annotator_id": {str(k): v for k, v in rater_to_annotator.items()},
        "annotator_gold_agreement": {
            str(a): {
                "num_annotations": s["n"],
                "agreement_with_gold": (
                    s["agree_gold"] / s["with_gold"] if s["with_gold"] else None
                ),
            }
            for a, s in sorted(rater_stats.items())
        },
    }
    meta_path = os.path.join(ROOT, "goemotions_meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Wrote metadata -> {meta_path}")

    agreements = sorted(
        (s["agree_gold"] / s["with_gold"], a, s["n"])
        for a, s in rater_stats.items()
        if s["with_gold"] >= 50
    )
    print("\nRater agreement with gold (annotators with >=50 annotations):")
    print(f"  worst 5: {[(a, round(v,3), n) for v, a, n in agreements[:5]]}")
    print(f"  best  5: {[(a, round(v,3), n) for v, a, n in agreements[-5:]]}")


if __name__ == "__main__":
    main()
