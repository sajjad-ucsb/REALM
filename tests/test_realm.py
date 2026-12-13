"""Offline checks. No pretrained weights, network, or benchmark files required."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path

import torch
from datasets import Dataset
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import (
    PreTrainedTokenizerFast,
    T5Config,
    T5ForConditionalGeneration,
    set_seed,
)

from realm.aggregation import dawid_skene, majority_vote
from realm.data import expertise, simulate, crowd_rows
from realm.grid import commands
from realm.summarize import collect, summarize
from realm.train import parse_args, run_dir, fit
from realm.trainer import restricted_loss


class AnnotationTests(unittest.TestCase):
    def test_regimes_and_replay(self):
        tasks = {"arc": [dict(input=str(i), label="a") for i in range(31)]}
        for regime, factor in [("shared", 3), ("sparse", 1)]:
            for noise in ("uniform", "systematic", "asymmetric"):
                args = tasks, expertise("D1"), 40, regime, noise
                rows = simulate(*args)
                self.assertEqual(rows.to_dict(), simulate(*args).to_dict())
                self.assertEqual(len(rows), 31 * factor)
                self.assertEqual(len(set(rows["original_idx"])), 31)
                self.assertNotIn("true_label", rows.column_names)
                self.assertNotIn("weight", rows.column_names)

    def test_joint(self):
        self.assertEqual(
            expertise("D3", joint=True),
            [[0.9, 0.5, 0.1], [0.1, 0.9, 0.5], [0.5, 0.1, 0.9]],
        )
        self.assertEqual(expertise("D2", joint=True)[1], [0.9, 0.1, 0.9])
        self.assertEqual(expertise("D1", joint=True)[1], [0.1, 0.9, 0.1])
        self.assertEqual(len(expertise("D3", 10)), 10)

    def test_systematic_wrap(self):
        rows = simulate(
            {"piqa": [dict(input="Q", label="a")]},
            [[0], [0], [0]],
            42,
            "shared",
            "systematic",
        )
        self.assertEqual(
            dict(zip(rows["annotator_id"], rows["label"])), {0: "b", 1: "a", 2: "b"}
        )

    def test_real_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "goemotions"
            path.mkdir()
            stats = {
                i: dict(num_annotations=110, agreement_with_gold=i / 20)
                for i in range(21)
            }
            meta = dict(num_annotators=21, annotator_gold_agreement=stats)
            (path / "goemotions_meta.json").write_text(json.dumps(meta))
            rows = [
                dict(
                    input="text",
                    label="a",
                    true_label="b",
                    annotator_id=i,
                    original_idx=i % 3,
                )
                for i in range(21)
            ]
            (path / "goemotions_annotations.json").write_text(
                "\n".join(map(json.dumps, rows))
            )
            shared, _ = crowd_rows(root, "goemotions", 40, "shared")
            sparse, _ = crowd_rows(root, "goemotions", 40, "sparse")
            self.assertEqual(len(shared), 20)
            self.assertNotIn(10, shared["annotator_id"])
            self.assertEqual(len(sparse), 3)
            self.assertNotIn("true_label", sparse.column_names)

    def test_aggregation(self):
        items = [i // 4 for i in range(20)]
        workers = list(range(4)) * 5
        labels = [0, 0, 0, 1, 0, 1, 1, 1, 0, 1, 1, 0, 0, 0, 1, 1, 1, 1, 0, 0]
        args = items, workers, labels, 2
        self.assertEqual(majority_vote(*args, seed=2), majority_vote(*args, seed=2))
        self.assertEqual(dawid_skene(*args, max_iter=2)[1], 1)
        self.assertEqual(dawid_skene(*args)[1], 0)

    def test_grid(self):
        for name, n in [("crowdsp", 18), ("obqa", 91), ("multi", 91)]:
            runs = {
                run_dir(parse_args(cmd)) for cmd in commands(name, "base", "original")
            }
            self.assertEqual(len(runs), n)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_args(["arc", "--method", "mv"])


class TrainingTests(unittest.TestCase):
    def test_likelihood_and_gradients(self):
        logits = torch.zeros(2, 3, 8, requires_grad=True)
        labels = torch.tensor([[3, 4, 1], [3, 6, 1]])
        tasks = torch.tensor([0, 1])
        omega = torch.zeros(2, 2, requires_grad=True)
        with torch.no_grad():
            logits[0, 1, 4] = torch.log(torch.tensor(3.0))
            logits[0, 1, 6] = 100  # excluded from the binary task
        loss = restricted_loss(
            logits,
            labels,
            tasks,
            [4, 5, 6],
            torch.tensor([2, 3]),
            omega[[0, 1], tasks].sigmoid(),
        )
        expected = -torch.log(torch.tensor([0.625, 1 / 3])).mean() + torch.log(
            torch.tensor(8.0)
        )
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertLess(omega.grad[0, 0], 0)
        self.assertEqual(omega.grad[0, 1], 0)
        self.assertEqual(logits.grad[0, 1, 6], 0)
        self.assertLess(logits.grad[0, 1, 4], 0)

    def test_tiny_training(self):
        vocab = {
            x: i
            for i, x in enumerate(
                ["<pad>", "</s>", "<unk>", "a", "b", "c", "d", "e", "question"]
            )
        }
        tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
        tok.pre_tokenizer = pre_tokenizers.Whitespace()
        tok.post_processor = processors.TemplateProcessing(
            single="$A </s>", special_tokens=[("</s>", 1)]
        )
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=tok, pad_token="<pad>", eos_token="</s>", unk_token="<unk>"
        )
        config = T5Config(
            vocab_size=len(vocab),
            d_model=16,
            d_ff=32,
            d_kv=8,
            num_heads=2,
            num_layers=1,
            decoder_start_token_id=0,
            dropout_rate=0.0,
        )
        gold = [dict(input="question", label=l) for l in "abcd"]
        tasks = {"arc": gold, "obqa": gold, "riddle": gold}
        test = {name: Dataset.from_list(v) for name, v in tasks.items()}
        matrix = expertise("D3", joint=True)
        train = simulate(tasks, matrix, 40, "sparse", "uniform")
        with tempfile.TemporaryDirectory() as tmp:
            for method in ["realm", "noisy"]:
                args = parse_args(
                    [
                        "multi",
                        "--method",
                        method,
                        "--distribution",
                        "D3",
                        "--steps",
                        "1",
                        "--batch-size",
                        "4",
                        "--grad-steps",
                        "1",
                        "--output",
                        tmp,
                    ]
                )
                set_seed(args.train_seed)
                result = fit(
                    args,
                    T5ForConditionalGeneration(config),
                    tokenizer,
                    train,
                    test,
                    3,
                    matrix,
                )
                self.assertEqual(set(result["accuracy"]), set(tasks))
                self.assertTrue((run_dir(args) / "metrics.json").is_file())
                if method == "realm":
                    self.assertTrue(
                        any(
                            b != 0.5
                            for row in result["learned_betas"].values()
                            for b in row
                        )
                    )
            rows = list(summarize(collect(Path(tmp))))
            self.assertEqual(len(rows), 8)
            self.assertEqual(sum(r.get("pairs", 0) for r in rows), 4)


if __name__ == "__main__":
    unittest.main()
