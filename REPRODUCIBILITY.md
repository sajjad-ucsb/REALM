# Reproducing the experiments

The reference is [arXiv v3](https://arxiv.org/pdf/2604.17289v3). This release consolidates the research scripts into one training command. It preserves the original text prompts, split order and single-task noise generation. The joint D3 matrix and nonuniform joint channels follow Appendix A because the available joint script implemented only uniform noise and lacked the D3 constructor.

## Which protocol to use

Use the same `--protocol` for every method in a comparison. The flag works with both `realm.train` and `realm.grid`.

| Setting | `original` (default) | `paper` |
|---|---|---|
| Learning-rate schedule | Linear, the original Transformers default | Cosine, as described in Section 4.1 |
| Noisy, oracle, MV and DS fine-tuning | Standard T5 sequence cross-entropy | Cross-entropy over the task's answer letters plus the same formatting loss as REALM |
| Optimizer | AdamW, default Transformers settings for standard SFT and PyTorch AdamW for REALM | PyTorch AdamW throughout |
| Dawid–Skene | Two EM iterations, reproducing the original stopping behavior | Log-likelihood convergence, up to 100 iterations |
| Default training seed | 0 for simulated runs, annotation seed for real runs | Annotation seed |

Both protocols retain the original REALM objective at the letter token and auxiliary full-vocabulary loss on the common prefix and end token. The original DS implementation measured convergence after subtracting each row maximum, so the statistic was always zero. The corrected version retains the normalization term. See [trainer.py](realm/trainer.py) and [aggregation.py](realm/aggregation.py).

**Limits of numerical reproduction.** The available launch scripts used several budgets, run numbers and expertise rates. They do not uniquely identify every published run. The presets use Appendix C step counts and the settings below. For example, some archived GoEmotions shared runs used 1,500 steps, and some SentPolarity large shared runs used 3,000. Some launchers encoded the learning rate in the run number, which also seeded training. Use `--train-seed` to reproduce a known run number separately from the annotation seed. Neither protocol guarantees exact table values. Hardware and library versions can also change scores.

## Inputs and evaluation

The model sees `predict: `, the question or comment, and lettered choices. The target is a lowercase letter. Evaluation decodes generated text with special tokens removed and counts exact matches to the gold letter. Test metrics are recorded at intervals and at the last step. The reported score always uses the last step. Validation splits are reconstructed for completeness and are unused by the training command.

Each result includes the resolved settings, model revision, sample counts, per-task accuracy, evaluation history, and, for REALM, the learned expertise for each worker present in the training data. Rows of `simulated_betas` refer to workers. The order of columns in both expertise fields is given by `tasks`. The test sets contain no worker features. During training the simulated true expertise and original gold labels are excluded from the model inputs.

## Data sources and split definitions

All downloads use [source URLs and SHA-256 hashes](realm/prepare/sources.json). [Prepared file hashes](realm/prepare/prepared.json) cover 35 files. The repository contains split indices and code. The datasets and pretrained models remain subject to their respective terms. Some crowd datasets contain offensive text and sensitive topics.

### Simulated annotations

| Name | Source and split | Train | Valid | Test | K | Max tokens |
|---|---|---:|---:|---:|---:|---:|
| `arc` | [ARC-Challenge](https://huggingface.co/datasets/allenai/ai2_arc), four-option examples | 1,117 | 295 | 1,165 | 4 | 200 |
| `obqa` | [OpenBookQA](https://allenai.org/data/open-book-qa), Main | 4,957 | 500 | 500 | 4 | 100 |
| `piqa` | [PIQA](https://yonatanbisk.com/piqa/), split public dev by stored indices | 16,113 | 919 | 919 | 2 | 100 |
| `riddle` | [RiddleSense](https://inklab.usc.edu/RiddleSense/), split public dev by stored indices | 3,510 | 511 | 510 | 5 | 100 |
| `pubmedqa` | [PubMedQA](https://github.com/pubmedqa/pubmedqa), labeled subset, context followed by question | 500 | 100 | 400 | 3 | 500 |

The exact reconstruction uses all 500 training records from the local PubMedQA split. The paper's longer-training discussion mentions 450. For RiddleSense the loader preserves the research code's handling of answers that are themselves a single letter from a to e. In one validation and one test row the literal answer “e” occurs in the first position. The original loader assigns label e to those rows even though the choice index would give a. The stored indices depend on the upstream row order.

The default QA run uses 200 updates, batch size 8, gradient accumulation 8, and model learning rate 0.00005. The grid uses annotation seeds 40, 41, 42, 43 and 45. It runs one oracle per size and dataset. The expertise rate defaults to 0.5 on PIQA and 1.0 elsewhere, including joint runs. These are reproducible presets drawn from the reported range. The complete per-cell selection record was unavailable. Use `--expertise-lr` to override them.

| Distribution | Single task | Joint tasks in ARC, OBQA, RiddleSense order |
|---|---|---|
| D1 | 0.9, 0.1, 0.1 | 0.9 on the diagonal, 0.1 elsewhere |
| D2 | 0.9, 0.9, 0.1 | 0.1 on the diagonal, 0.9 elsewhere |
| D3 | 0.9, 0.5, 0.1 | Each successive row shifts the previous row one place right |

Sparse simulation shuffles and partitions the items across workers. Shared simulation collects a label from every worker for each item. With probability equal to the worker's assigned expertise, the label is correct. Otherwise the selected channel applies.

- **Uniform** samples from the other K − 1 labels.
- **Asymmetric** assigns weight 4 to the cyclic successor and 1 to each other incorrect label. For K = 4 this gives 4/6, despite the 57% example in Appendix A.
- **Systematic** uses `(true_index + worker_index + 1) % K` with zero-based indices. When K divides the offset this returns the true label, including for worker 1 on PIQA and worker 2 on PubMedQA. This preserves the original formula and can raise actual agreement above the assigned expertise.

### Real annotations

The contrast pool selects the lowest and highest **m** workers by training agreement among workers with at least 100 annotations and defined agreement. Gold agreement is used to construct the experiment. The REALM loss learns expertise from the selected noisy labels. Sparse runs sample one available annotation per retained item. Shared runs use all available labels from selected workers. The following counts precede MV or DS aggregation.

| Name | Source | m | Sparse | Shared | Test | K | Max tokens | Expertise LR sparse / shared |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `wikiattack` | [Wikipedia Talk Personal Attacks](https://figshare.com/articles/dataset/4054689) | 150 | 34,034 | 52,342 | 22,878 | 2 | 256 | 0.1 / 0.1 |
| `wikitoxicity` | [Wikipedia Talk Toxicity](https://figshare.com/articles/dataset/4563973) | 150 | 40,603 | 70,124 | 28,054 | 3 | 256 | 0.1 / 0.01 |
| `crowdsp` | SentPolarity, Rodrigues et al. via [Logic-LNCL](https://github.com/junchenzhi/Logic-LNCL/tree/master/sentiment/data) | 20 | 4,983 | 18,037 | 5,211 | 2 | 96 | 0.01 / 0.005 |
| `goemotions` | [GoEmotions](https://github.com/google-research/google-research/tree/master/goemotions), Ekman-7 | 10 | 19,939 | 28,611 | 4,968 | 7 | 128 | 0.01 / 0.01 |

Wikipedia uses the official splits and plurality gold, excluding ties from gold evaluation. SentPolarity uses supplied gold ratings and reserves one tenth of the held-out file for validation. GoEmotions retains single Ekman-group labels and only uses raw ratings of comments in the official training split. Oracle runs train on the full available gold train split.

The grid uses seeds 40, 41 and 42. Base runs use 3,000 updates with batch size 64. Large runs use 2,000 updates with batch size 16 and four accumulation steps. GoEmotions uses 1,000 updates at either size. To reduce memory usage, decrease `--batch-size` to a divisor of 64. The default accumulation count adjusts to preserve the effective batch size on one GPU.

## Further experiments

Use the same annotation seed for paired methods. The following commands illustrate individual settings. Omit `--expertise-lr` when switching to a baseline.

```bash
# Tables 6 and 11, graded and one-reliable-worker pools
python -m realm.train obqa --distribution D3 --workers 5
python -m realm.train obqa --distribution D1 --workers 10

# Longer training and the Table 8 expertise-rate sweep
python -m realm.train arc --steps 1000 --eval-steps 100
for rate in 0.01 0.05 0.1 0.5 1.0; do
  python -m realm.train arc --expertise-lr "$rate"
done

# Shared annotations and aggregation, Tables 9 and 10
python -m realm.train piqa --regime shared --method mv
python -m realm.train piqa --regime shared --method ds --distribution D3 --steps 2000
```

## Verification scope

The reconstructed QA inputs and targets were checked row by row against the research splits. The 20 prepared crowd files matched the research copies byte for byte. CPU checks used Python 3.11 and PyTorch 2.1.2, including short pretrained Flan-T5-small runs. These checks cover data preparation, training, generation and result collection. The full multi-seed training grid and published accuracy tables have not been independently rerun in this release.
