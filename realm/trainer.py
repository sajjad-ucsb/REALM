"""Restricted label-token likelihood and joint expertise optimization."""

import torch
from torch import nn
from torch.nn import functional as F
from transformers import Seq2SeqTrainer, default_data_collator


def restricted_loss(logits, labels, tasks, answer_ids, counts, beta=None):
    """Use only the K relevant tokens at the letter position of each target.

    Targets share a prefix and EOS. Keep the original auxiliary full-vocabulary
    cross entropy at those format positions so that T5 can generate the answer.
    """
    # The final non-EOS token in each target encodes its letter.
    positions = labels.ne(-100).sum(1) - 2
    batch = torch.arange(len(labels), device=labels.device)
    ids = torch.as_tensor(answer_ids, device=labels.device)
    scores = logits[batch, positions][:, ids].float()
    valid = torch.arange(len(ids), device=labels.device)[None, :] < counts[tasks, None]
    scores = scores.masked_fill(~valid, -torch.inf)
    targets = (labels[batch, positions, None] == ids).long().argmax(1)
    log_p = F.log_softmax(scores, dim=-1)[batch, targets]
    if beta is not None:
        p = beta * log_p.exp() + (1 - beta) / counts[tasks]
        log_p = p.clamp_min(1e-10).log()
    other = labels.clone()
    other[batch, positions] = -100
    format_loss = F.cross_entropy(logits.flatten(0, 1), other.flatten())
    return -log_p.mean() + format_loss


class RealmTrainer(Seq2SeqTrainer):
    def __init__(self, *args, answer_ids, counts, expertise_lr, **kwargs):
        super().__init__(*args, **kwargs)
        self.answer_ids = answer_ids
        self.counts = torch.tensor(counts, device=self.args.device)
        self.expertise_lr = expertise_lr

    def create_optimizer(self):
        if self.optimizer is None:
            model = self.model
            groups = [
                dict(
                    params=[
                        p for name, p in model.named_parameters() if name != "omega"
                    ],
                    lr=self.args.learning_rate,
                )
            ]
            if hasattr(model, "omega"):
                groups.append(dict(params=[model.omega], lr=self.expertise_lr))
            self.optimizer = torch.optim.AdamW(groups)
        return self.optimizer

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        tasks = inputs.pop("task", None)
        workers = inputs.pop("annotator_id", None)
        outputs = model(**inputs)
        if tasks is None:
            if model.training:
                raise ValueError("Missing task indices during training")
            loss = outputs.loss
        else:
            beta = None
            if hasattr(model, "omega"):
                beta = torch.sigmoid(model.omega[workers, tasks])
            loss = restricted_loss(
                outputs.logits,
                inputs["labels"],
                tasks,
                self.answer_ids,
                self.counts,
                beta,
            )
        return (loss, outputs) if return_outputs else loss


def build_trainer(args, model, tokenizer, train, tests, counts, workers, training_args):
    restricted = args.method == "realm" or args.protocol == "paper"
    if args.method == "realm":
        model.register_parameter(
            "omega", nn.Parameter(torch.zeros(workers, len(tests)))
        )
    letters = list("abcdefg"[: max(counts)])
    encodings = [tokenizer.encode(c, add_special_tokens=False) for c in letters]
    answer_ids = [ids[-1] for ids in encodings]
    if (
        len(set(answer_ids)) != len(letters)
        or len({tuple(ids[:-1]) for ids in encodings}) != 1
    ):
        raise ValueError("Expected distinct single-token answers after a common prefix")
    for c, ids in zip(letters, encodings):
        if tokenizer.encode(c) != ids + [tokenizer.eos_token_id]:
            raise ValueError("Expected T5 targets ending with EOS")

    def tokenize(rows):
        out = tokenizer(
            ["predict: " + x for x in rows["input"]],
            max_length=args.max_length,
            truncation=True,
            padding="max_length",
            return_token_type_ids=False,
        )
        out["labels"] = tokenizer(text_target=rows["label"])["input_ids"]
        if restricted and "task" in rows:
            out["task"] = rows["task"]
            if args.method == "realm":
                out["annotator_id"] = rows["annotator_id"]
        return out

    def encode(ds):
        return ds.map(tokenize, batched=True, remove_columns=ds.column_names)

    def metrics(pred):
        def decode(ids):
            ids = ids.copy()
            ids[ids == -100] = tokenizer.pad_token_id
            return tokenizer.batch_decode(ids, skip_special_tokens=True)

        preds, refs = decode(pred.predictions), decode(pred.label_ids)
        return {"accuracy": sum(p == r for p, r in zip(preds, refs)) / len(refs)}

    trainer = RealmTrainer if restricted else Seq2SeqTrainer
    extra = (
        dict(answer_ids=answer_ids, counts=counts, expertise_lr=args.expertise_lr)
        if restricted
        else {}
    )
    # All inputs have fixed length and all targets have the same token count.
    return trainer(
        model=model,
        tokenizer=tokenizer,
        args=training_args,
        data_collator=default_data_collator,
        train_dataset=encode(train),
        eval_dataset={n: encode(ds) for n, ds in tests.items()},
        compute_metrics=metrics,
        **extra
    )
