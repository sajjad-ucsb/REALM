<p align="center"><img src="logo.png" alt="" width="84"></p>

# REALM

**Reliable Expertise-Aware Language Model Fine-Tuning from Noisy Annotations**<br>
Sajjad Ghiasvand, Mark Beliaev, Mahnoosh Alizadeh, and Ramtin Pedarsani<br>
EMNLP 2026 · [Paper](https://arxiv.org/abs/2604.17289) · [Experiment settings and data sources](REPRODUCIBILITY.md)

REALM learns how much to trust each annotator while fine-tuning Flan-T5. For a task with $K$ labels, the probability of an observed label $y$ from worker $i$ is

$$
p(y \mid x,i) = \sigma(\omega_i)\,p_\theta(y \mid x) + \frac{1-\sigma(\omega_i)}{K}.
$$

The model distribution is normalized over the task's answer tokens. Joint training learns a separate scalar for each worker and task. Inference uses only the prompt and answer choices.

This release covers the four crowdsourced datasets, five simulated QA benchmarks, and joint ARC, OpenBookQA and RiddleSense experiments. **Before comparing scores**, read the [protocol differences](REPRODUCIBILITY.md#which-protocol-to-use). The research scripts and paper differ in several settings, and the exact settings for every published cell are unavailable.

## Quick start

Use Python 3.11 on Linux. Run all commands from the repository root.

```bash
git clone https://github.com/sajjad-ucsb/REALM.git
cd REALM
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip check
python -m unittest discover -s tests -v
```

The tests train a tiny, randomly initialized T5 offline. For an NVIDIA GPU with a compatible driver, replace the CPU installation line with the following command and expose one GPU per training process.

```bash
python -m pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cu121
export CUDA_VISIBLE_DEVICES=0
```

### Try a paired run

Download OpenBookQA and run a short end-to-end check. The first training command downloads Flan-T5-small from Hugging Face. The sample limit and short budget are for testing.

```bash
python -m realm.prepare obqa
for method in realm noisy; do
  OMP_NUM_THREADS=3 python -m realm.train obqa --size small --method "$method" \
    --steps 12 --eval-steps 6 --batch-size 4 --grad-steps 1 --limit 32
done
python -m realm.summarize
```

Each command writes a `metrics.json` under `results/<dataset>/<size>/<method>-<seed>-<hash>/`. Check that the summary has two rows and one pair. Repeating a completed configuration skips it. Use a different `--output` directory to start an independent rerun. Add `--save-model` to save the final model and tokenizer alongside the metrics.

## Run experiments

Prepare only the datasets you need, or run `python -m realm.prepare all`. Raw files and prepared splits stay under `data/`. The downloader checks SHA-256 hashes before preprocessing and verifies the generated files. Use `python -m realm.prepare all --verify-only` to check an existing installation offline.

```bash
# Simulated annotations, D1, uniform noise, sparse regime
python -m realm.prepare arc obqa riddle
python -m realm.train arc --method realm --size base --seed 40
python -m realm.train arc --method noisy --size base --seed 40

# Joint training with a 3 by 3 expertise matrix
python -m realm.train multi --distribution D3 --noise asymmetric

# Real crowd annotations, shared regime
python -m realm.prepare crowdsp
for method in realm noisy mv ds; do
  python -m realm.train crowdsp --regime shared --method "$method"
done
```

Use `--method oracle` for training on gold labels. Majority vote (`mv`) and Dawid–Skene (`ds`) require shared single-task data. See `python -m realm.train --help` for overrides or use `--dry-run` to inspect a resolved configuration without downloading weights.

### Reproduce a set of comparisons

`realm.grid` prints shell commands by default. Inspect the plan before using `--execute`, which runs jobs sequentially and stops on failure. Preparing the corresponding datasets is a separate step.

```bash
python -m realm.grid real                  # Table 1
python -m realm.grid qa                    # Single-task QA comparisons and oracles
python -m realm.grid multi                 # Tables 4 and 15
python -m realm.grid obqa --size base      # One dataset and size
python -m realm.grid obqa --size base --execute
python -m realm.summarize results > summary.csv
```

The CSV reports the seed count, mean accuracy and population standard deviation in percent. REALM rows include the mean difference from noisy SFT in percentage points on matched seeds. The paired two-sided t-test requires at least three pairs and nonconstant differences. Joint runs report both per-task scores and an example-weighted overall accuracy. See [reproduction notes](REPRODUCIBILITY.md) for ablations, data splits and limitations.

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
