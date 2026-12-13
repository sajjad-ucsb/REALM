"""Fine-tune Flan-T5 on real or simulated annotations."""

import argparse
import hashlib
import json
from pathlib import Path

from .data import AGGREGATORS, CROWD, MULTI, TASKS, load

REVISIONS = dict(
    small="0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab",
    base="7bcac572ce56db69c1ea7c8af255c5d7c9672fc2",
    large="0613663d0d48ea86ba8cb3d7a44f0f65dc596a2a",
)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=[*TASKS, "multi"])
    p.add_argument(
        "--method", choices=["realm", "noisy", "oracle", "mv", "ds"], default="realm"
    )
    p.add_argument("--size", choices=REVISIONS, default="base")
    p.add_argument(
        "--protocol",
        choices=["original", "paper"],
        default="original",
        help="Research code settings or cosine decay and restricted SFT",
    )
    p.add_argument("--regime", choices=["sparse", "shared"], default="sparse")
    p.add_argument("--distribution", choices=["D1", "D2", "D3"])
    p.add_argument("--workers", type=int, choices=[3, 5, 10])
    p.add_argument("--noise", choices=["uniform", "asymmetric", "systematic"])
    p.add_argument("--seed", type=int, default=40, help="Annotation seed")
    p.add_argument("--train-seed", type=int, help="Override optimizer and sampler seed")
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--expertise-lr", type=float)
    p.add_argument("--steps", type=int)
    p.add_argument("--eval-steps", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--grad-steps", type=int)
    p.add_argument("--bf16", action="store_true")
    p.add_argument(
        "--limit",
        type=int,
        help="Smoke test with at most N training rows total and N test rows per task",
    )
    p.add_argument("--output", default="results")
    p.add_argument("--save-model", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    real = a.dataset in CROWD
    if a.method in AGGREGATORS and (a.regime != "shared" or a.dataset == "multi"):
        p.error("MV and DS require --regime shared and a single dataset")
    if a.method != "realm" and a.expertise_lr is not None:
        p.error("--expertise-lr applies only to REALM")
    if real or a.method == "oracle":
        if a.noise or a.workers or a.distribution:
            p.error("Simulation options require a noisy QA experiment")
    else:
        a.workers = a.workers or 3
        a.distribution = a.distribution or "D1"
        a.noise = a.noise or "uniform"
        if a.workers != 3 and (a.dataset == "multi" or a.distribution == "D2"):
            p.error("Larger worker pools require a single task with D1 or D3")
    if a.method == "realm" and a.expertise_lr is None:
        if real:
            a.expertise_lr = CROWD[a.dataset][1 if a.regime == "sparse" else 2]
        else:
            a.expertise_lr = 0.5 if a.dataset == "piqa" else 1.0
    if a.train_seed is None:
        a.train_seed = a.seed if real or a.protocol == "paper" else 0
    if a.steps is None:
        a.steps = (
            200
            if not real
            else (
                1000
                if a.dataset == "goemotions"
                else 2000 if a.size == "large" else 3000
            )
        )
    if a.eval_steps is None:
        a.eval_steps = min(a.steps, 500 if real else 50)
    if a.batch_size is None:
        a.batch_size = 8 if not real else (16 if a.size == "large" else 64)
    if a.grad_steps is None:
        if a.batch_size <= 0 or 64 % a.batch_size:
            p.error("Select a batch size dividing 64 or specify --grad-steps")
        a.grad_steps = 64 // a.batch_size
    for field in [
        "batch_size",
        "grad_steps",
        "steps",
        "eval_steps",
        "limit",
        "lr",
        "expertise_lr",
    ]:
        v = getattr(a, field)
        if v is not None and not 0 < v < float("inf"):
            p.error(f"{field} must be positive and finite")
    if not (0 <= a.seed < 2**32 - 2 and 0 <= a.train_seed < 2**32):
        p.error(
            "Seeds must fit in an unsigned 32-bit integer with room for task offsets"
        )
    a.max_length = max(
        TASKS[n][1] for n in (MULTI if a.dataset == "multi" else [a.dataset])
    )
    a.model = "google/flan-t5-" + a.size
    a.revision = REVISIONS[a.size]
    return a


def config(args):
    return {k: v for k, v in vars(args).items() if k not in ("dry_run", "output")}


def run_dir(args):
    digest = hashlib.sha256(
        json.dumps(config(args), sort_keys=True).encode()
    ).hexdigest()[:12]
    return (
        Path(args.output)
        / args.dataset
        / args.size
        / f"{args.method}-{args.seed}-{digest}"
    )


def run(args):
    from transformers import AutoTokenizer, T5ForConditionalGeneration, set_seed

    settings = dict(revision=args.revision)
    train, tests, workers, matrix = load(args)
    if args.limit:

        def cap(ds):
            return ds.select(range(min(args.limit, len(ds))))

        train = cap(train)
        tests = {n: cap(ds) for n, ds in tests.items()}
    set_seed(args.train_seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model, **settings)
    model = T5ForConditionalGeneration.from_pretrained(
        args.model, use_safetensors=True, **settings
    )
    return fit(args, model, tokenizer, train, tests, workers, matrix)


def fit(args, model, tokenizer, train, tests, workers, matrix):
    import torch
    from transformers import Seq2SeqTrainingArguments
    from .trainer import build_trainer

    path = run_dir(args)
    train_args = Seq2SeqTrainingArguments(
        str(path),
        seed=args.train_seed,
        max_steps=args.steps,
        learning_rate=args.lr,
        lr_scheduler_type="linear" if args.protocol == "original" else "cosine",
        gradient_accumulation_steps=args.grad_steps,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        remove_unused_columns=False,
        evaluation_strategy="steps",
        eval_steps=args.eval_steps,
        logging_steps=args.eval_steps,
        report_to="none",
        save_strategy="no",
        predict_with_generate=True,
        generation_max_length=16,
        bf16=args.bf16,
    )
    if train_args.n_gpu > 1 or train_args.world_size > 1:
        raise ValueError(
            "Select a single GPU with CUDA_VISIBLE_DEVICES to preserve the batch size."
        )
    counts = [TASKS[n][0] for n in tests]
    trainer = build_trainer(
        args, model, tokenizer, train, tests, counts, workers, train_args
    )
    trainer.train()
    history = {}
    for row in trainer.state.log_history:
        for n in tests:
            key = f"eval_{n}_accuracy"
            if key in row:
                history.setdefault(row["step"], {})[n] = row[key]
    if args.steps not in history:
        history[args.steps] = {
            n: trainer.evaluate(eval_dataset=ds)["eval_accuracy"]
            for n, ds in trainer.eval_dataset.items()
        }
    accuracy = history[args.steps]
    result = dict(
        config=config(args),
        train_rows=len(train),
        test_rows={n: len(t) for n, t in tests.items()},
        tasks=list(tests),
        simulated_betas=matrix,
        accuracy=accuracy,
        history=history,
        test_accuracy=sum(len(t) * accuracy[n] for n, t in tests.items())
        / sum(map(len, tests.values())),
    )
    if args.method == "realm":
        ids = sorted(set(train["annotator_id"]))
        result["learned_betas"] = {
            i: torch.sigmoid(model.omega[i]).detach().cpu().tolist() for i in ids
        }
    if args.save_model:
        trainer.save_model(str(path / "model"))
    tmp = path / "metrics.tmp"
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    tmp.replace(path / "metrics.json")
    print(f"Test accuracy {result['test_accuracy']:.4f} | {path/'metrics.json'}")
    return result


def main(argv=None):
    args = parse_args(argv)
    print(json.dumps(config(args), indent=2))
    path = run_dir(args)
    if args.dry_run:
        print(path)
    elif (path / "metrics.json").exists():
        print(f"Already complete at {path}. Use --output for an independent rerun.")
    else:
        run(args)


if __name__ == "__main__":
    main()
