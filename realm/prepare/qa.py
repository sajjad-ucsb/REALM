"""Rebuild the original QA splits from upstream files and row indices."""

import json
from pathlib import Path
from zipfile import ZipFile

import pyarrow.parquet as pq

DATASETS = ("arc", "obqa", "piqa", "pubmedqa", "riddle")


def multiple_choice(lines, normalize=False):
    for row in map(json.loads, lines):
        question = row["question"]["stem"]
        if normalize:
            question = " ".join(question.split())
        options = {c["label"]: c["text"] for c in row["question"]["choices"]}
        yield question, list(options.values()), options[row["answerKey"]]


def read_split(root, split):
    name = root.name
    if name == "arc":
        path = root / ("validation.parquet" if split == "valid" else split + ".parquet")
        for row in pq.read_table(path).to_pylist():
            choices = row["choices"]["text"]
            if len(choices) == 4:
                yield row["question"], choices, choices[
                    row["choices"]["label"].index(row["answerKey"])
                ]
        return
    if name == "obqa":
        part = "dev" if split == "valid" else split
        with ZipFile(root / "obqa.zip") as z, z.open(
            f"OpenBookQA-V1-Sep2018/Data/Main/{part}.jsonl"
        ) as f:
            yield from multiple_choice(f)
        return

    indices = json.loads(Path(__file__).with_name(name + "_indices.json").read_text())
    part = "train" if split == "train" else "dev"
    if name == "piqa":
        prefix = "physicaliqa-train-dev/" + part
        with ZipFile(root / "piqa.zip") as z:
            examples = map(json.loads, z.read(prefix + ".jsonl").splitlines())
            labels = map(int, z.read(prefix + "-labels.lst").splitlines())
            rows = [
                (x["goal"], [x["sol1"], x["sol2"]], x[f"sol{y+1}"])
                for x, y in zip(examples, labels, strict=True)
            ]
    elif name == "riddle":
        with (root / f"rs_{part}.jsonl").open() as f:
            rows = list(multiple_choice(f, normalize=part == "dev"))
    elif name == "pubmedqa":
        records = json.loads((root / "pubmedqa.json").read_text())
        rows = [
            (
                " \n ".join(x["CONTEXTS"] + [x["QUESTION"]]),
                ["yes", "no", "maybe"],
                x["final_decision"],
            )
            for x in records.values()
        ]
    for i in indices.get(split, range(len(rows))):
        yield rows[i]


def prepare(root):
    for split in ("train", "valid", "test"):
        rows = list(read_split(root, split))
        path = root / f"{root.name}_{split}.json"
        with path.open("w") as out:
            for question, choices, answer in rows:
                options = "\n".join(
                    f"({letter}) {choice}" for letter, choice in zip("abcde", choices)
                )
                # Preserve the original loader's treatment of literal letter answers.
                label = (
                    answer
                    if answer in list("abcde")
                    else "abcde"[choices.index(answer)]
                )
                out.write(
                    json.dumps(
                        dict(
                            input=f"{question}\nAnswer Choices:\n{options}", label=label
                        )
                    )
                    + "\n"
                )
        print(f"Wrote {len(rows)} examples to {path}")
