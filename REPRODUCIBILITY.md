# Reproducing the REALM experiments

Follow the [installation instructions](README.md#quick-start), then run the commands below from the repository root with one GPU visible.

## Main results

Prepare the nine datasets once. Choose a grid by table number in the [paper](https://arxiv.org/pdf/2604.17289). Omit `--execute` to preview the commands.

```bash
python -m realm.prepare all

# Table 1 · Real crowd annotations
python -m realm.grid real --protocol paper --execute

# Tables 2, 3, 13 and 14 · Single-task QA
python -m realm.grid qa --protocol paper --execute

# Tables 4 and 15 · Joint training on ARC, OpenBookQA and RiddleSense
python -m realm.grid multi --protocol paper --execute

python -m realm.summarize results > summary.csv
```

## Training settings

All runs use Flan-T5, AdamW, a cosine schedule, a model learning rate of `5e-5` and an effective batch size of 64.

| Experiments | Model size | Steps | Batch × accumulation | Seeds |
|---|---|---:|---:|---|
| WikiAttack, WikiToxicity, SentPolarity | Base | 3,000 | 64 × 1 | 40, 41, 42 |
| WikiAttack, WikiToxicity, SentPolarity | Large | 2,000 | 16 × 4 | 40, 41, 42 |
| GoEmotions | Base / Large | 1,000 | 64 × 1 / 16 × 4 | 40, 41, 42 |
| Single-task and joint QA | Small, Base, Large | 200 | 8 × 8 | 40, 41, 42, 43, 45 |

**Real annotations.** Sparse training uses one label per item. Shared training keeps all available labels and includes majority vote and Dawid–Skene alongside REALM and noisy SFT.

**Simulated annotations.** The QA grids cross expertise distributions D1, D2 and D3 with uniform, asymmetric and systematic noise. Each pair of REALM and noisy SFT runs uses the same annotations.

## Ablations

For a single setting, start with `python -m realm.train obqa --protocol paper --size base --seed 40` and add the flags below. Run each comparison on `arc`, `obqa`, `piqa`, `pubmedqa` and `riddle` with uniform noise and five paired seeds. Use fresh annotation seeds for Tables 6, 7 and 11.

| Paper | Setting | Flags |
|---|---|---|
| Tables 6 and 11 | Annotator count | `--workers` 3, 5 or 10 with `--distribution D3` or `--distribution D1`, respectively |
| Table 7 | Training duration | `--distribution D1` with `--steps` 200 or 1000 |
| Table 8 | Expertise learning rate | `--expertise-lr` 0.01, 0.05, 0.1, 0.5 or 1.0 |
| Table 9 | Shared labels | `--regime shared --distribution D1` with `--method` set to `realm`, `noisy`, `mv` or `ds` |
| Table 10 | REALM vs. Dawid–Skene | `--regime shared --distribution D3` with `--method` set to `realm` or `ds` and `--steps` set to 200, 1000 or 2000 |

## Evaluation

`summary.csv` reports final test accuracy, standard deviation across seeds and paired differences from noisy SFT. Joint runs include per-task scores and an example-weighted overall score. For Table 5, average `learned_betas` from the REALM runs’ `metrics.json` files across five seeds.
