<h1 align="center">
  <img src="logo.png" width="72" alt=""><br>
  REALM
</h1>

<p align="center">
  <strong>Reliable Expertise-Aware Language Model Fine-Tuning from Noisy Annotations</strong>
</p>

<p align="center">
  Sajjad Ghiasvand · Mark Beliaev · Mahnoosh Alizadeh · Ramtin Pedarsani<br>
  <sub>University of California, Santa Barbara</sub>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2604.17289"><img src="https://img.shields.io/badge/EMNLP-2026-6338B6?style=flat-square" alt="EMNLP 2026"></a>
  <a href="https://arxiv.org/pdf/2604.17289"><img src="https://img.shields.io/badge/arXiv-2604.17289-B31B1B?style=flat-square" alt="Paper on arXiv"></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/Python-3.11-326B96?style=flat-square" alt="Python 3.11"></a>
  <a href="requirements.txt"><img src="https://img.shields.io/badge/PyTorch-2.1.2-D64F32?style=flat-square" alt="PyTorch 2.1.2"></a>
</p>

<p align="center">
  <a href="#results">Results</a> ·
  <a href="#method">Method</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#experiments">Experiments</a> ·
  <a href="REPRODUCIBILITY.md">Reproducibility</a> ·
  <a href="#citation">Citation</a>
</p>

**How can a model learn which annotators to trust when each example has only one label?** REALM learns a reliability score for each annotator while fine-tuning Flan-T5. It uses annotator IDs during training and needs only the prompt and answer choices at inference.

## Results

On **WikiAttack, WikiToxicity and SentPolarity**, REALM beat the strongest applicable baseline in all 12 settings, by **2.9 percentage points** on average. On GoEmotions, where raters had similar reliability, the difference stayed within 0.4 points.

![Table 1. REALM gains for Flan-T5 Base and Large under sparse and shared annotations. The largest gain is 7.7 percentage points on sparse WikiAttack with Base.](assets/crowd-results.svg)

*Reported in [Table 1](https://arxiv.org/pdf/2604.17289#page=6), averaged over three seeds. Sparse uses one label per item. Shared keeps all available labels from the selected annotators.*

Across five QA benchmarks with simulated annotations, REALM outperformed noisy fine-tuning in **152 of 162** single-task and joint settings, with an average gain of **5.0 percentage points**.

## Method

For a task with $K$ answer choices, REALM models an annotation from worker $i$ as a mixture of the model's prediction and a uniform guess.

$$
p(y \mid x,i) = \underbrace{\beta_i\,p_\theta(y \mid x)}_{\text{model prediction}} + \underbrace{(1-\beta_i)\,\frac{1}{K}}_{\text{uniform guess}},
\qquad \beta_i = \sigma(\omega_i).
$$

When $\beta_i$ is high, the worker's label has more influence on training. When it is close to zero, the label has little influence. In joint training, each worker gets a separate score for each task.

[Loss implementation](realm/trainer.py) · [Annotation simulator](realm/data.py) · [Aggregation baselines](realm/aggregation.py)

## Quick start

### 1. Set up the environment

Run these commands on Linux with Python 3.11. The default installation uses the CPU.

```bash
git clone https://github.com/sajjad-ucsb/REALM.git
cd REALM
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip check
```

<details>
<summary><strong>Using an NVIDIA GPU with CUDA 12.1</strong></summary>

With a compatible driver, replace the CPU installation line above with these commands. Select one GPU per training process to preserve the effective batch size.

```bash
python -m pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cu121
export CUDA_VISIBLE_DEVICES=0
```

</details>

### 2. Check the installation

The offline tests train a tiny, randomly initialized T5. They require no benchmark data or pretrained weights.

```bash
python -m unittest discover -s tests -v
```

### 3. Compare REALM and noisy SFT

This short run downloads OpenBookQA and Flan-T5-small, then trains each method for 12 steps on the same 32 examples.

```bash
python -m realm.prepare obqa
for method in realm noisy; do
  OMP_NUM_THREADS=3 python -m realm.train obqa --size small --method "$method" \
    --steps 12 --eval-steps 6 --batch-size 4 --grad-steps 1 --limit 32
done
python -m realm.summarize
```

**What to expect** · In a fresh checkout, the summary shows two rows and one matched pair. This run checks the training pipeline. Use the full budgets below for benchmark comparisons.

## Experiments

> [!IMPORTANT]
> The research scripts and paper differ in the learning-rate schedule, baseline loss and other settings. The default is `--protocol original`. Use `--protocol paper` for the settings described in the paper. Review the [protocol comparison](REPRODUCIBILITY.md#which-protocol-to-use) before comparing scores. Exact settings for every published run were unavailable.

| Experiment | Dataset names | Paper |
|---|---|---|
| Real crowd labels | `wikiattack` · `wikitoxicity` · `crowdsp` · `goemotions` | Table 1 |
| Simulated QA labels | `arc` · `obqa` · `piqa` · `pubmedqa` · `riddle` | Tables 2–3 |
| Joint training | `multi` combines ARC, OpenBookQA and RiddleSense | Tables 4 and 15 |

### Run a single comparison

Choose a recipe below. Each one prepares its own data.

<details open>
<summary><strong>Real annotations</strong> · SentPolarity with shared labels</summary>

```bash
python -m realm.prepare crowdsp
for method in realm noisy mv ds; do
  python -m realm.train crowdsp --regime shared --method "$method"
done
```

Majority vote (`mv`) and Dawid–Skene (`ds`) require shared single-task data. Use `--method oracle` to train on gold labels.

</details>

<details>
<summary><strong>Simulated annotations</strong> · ARC with one reliable worker and two noisy workers</summary>

```bash
python -m realm.prepare arc
for method in realm noisy; do
  python -m realm.train arc --method "$method" --size base --seed 40 \
    --distribution D1 --noise uniform --regime sparse
done
```

</details>

<details>
<summary><strong>Joint training</strong> · Three tasks with a 3 × 3 expertise matrix</summary>

```bash
python -m realm.prepare arc obqa riddle
python -m realm.train multi --distribution D3 --noise asymmetric
```

</details>

Use `python -m realm.train --help` to see all options. Add `--dry-run` to a training command to inspect its settings without downloading model weights.

### Run a full grid

The preparation command verifies SHA-256 hashes for both downloads and prepared splits. The grid commands **print the training plan** by default.

```bash
python -m realm.prepare all
python -m realm.grid real
python -m realm.grid qa
python -m realm.grid multi
```

To run one dataset and model size, preview the commands and then add `--execute`. Jobs run sequentially and stop on failure.

```bash
python -m realm.grid obqa --size base
python -m realm.grid obqa --size base --execute
python -m realm.summarize results > summary.csv
```

<details>
<summary><strong>Output files, reruns and paired statistics</strong></summary>

| Path | Contents |
|---|---|
| `data/<dataset>/` | Raw downloads and prepared splits. Run `python -m realm.prepare all --verify-only` to check all nine datasets offline. |
| `results/<dataset>/<size>/<method>-<seed>-<hash>/metrics.json` | Run settings, evaluation history, final accuracy and learned expertise for REALM. |
| `summary.csv` | Seed counts, mean accuracy, population standard deviation and paired comparisons. |

Completed configurations are skipped. Choose another `--output` directory for an independent rerun. Add `--save-model` to keep the final model and tokenizer beside the metrics.

REALM rows report the mean difference from noisy SFT in percentage points on matched seeds. The paired two-sided t-test requires at least three pairs with nonconstant differences. Joint runs report per-task scores and an example-weighted overall accuracy.

</details>

See the [reproduction guide](REPRODUCIBILITY.md) for data sources, splits, training budgets and ablations.

## Citation

```bibtex
@article{ghiasvand2026realm,
  title = {{REALM}: Reliable Expertise-Aware Language Model Fine-Tuning from Noisy Annotations},
  author = {Ghiasvand, Sajjad and Beliaev, Mark and Alizadeh, Mahnoosh and Pedarsani, Ramtin},
  journal = {arXiv preprint arXiv:2604.17289},
  year = {2026},
  url = {https://arxiv.org/abs/2604.17289}
}
```
