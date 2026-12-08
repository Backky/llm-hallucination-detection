# Hybrid Hallucination Detection for LLMs

Detects whether an answer to a question is **hallucinated** by combining three signals from an open-weight LLM (Qwen2.5-1.5B-Instruct):

| Signal | What it measures | Inspired by |
|---|---|---|
| **Uncertainty** | Token log-probabilities and entropy of the answer under the model | standard likelihood baselines |
| **Sampling consistency** | Embedding similarity between the answer and 5 answers the model samples itself | SelfCheckGPT (Manakul et al., EMNLP 2023) |
| **Hidden-state probe** | Logistic-regression probe on the residual stream at the answer's last token | SAPLMA (Azaria & Mitchell, Findings of EMNLP 2023) |

A small logistic-regression **fusion model** combines them (*Hybrid*). It's evaluated on **HaluEval QA** and **TruthfulQA**, both in-domain and cross-benchmark. All labels come from the benchmarks themselves.

The full write-up is in [`REPORT.md`](REPORT.md), and the numbers are in [`results/results.md`](results/results.md).

## Reproduce

```powershell
# Python 3.12
python -m venv .venv
.venv\Scripts\pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\pip install -r requirements.txt

.venv\Scripts\python run_extract.py      # GPU: about 3.6k forward passes + 1.8k x 5 samples
.venv\Scripts\python run_evaluate.py     # CPU: trains/evaluates detectors, writes results/
```

`run_extract.py --limit 60` runs a quick smoke test.

## Layout

```
src/config.py     model, sizes, seeds
src/data.py       HaluEval / TruthfulQA loaders, question-level splits
src/extract.py    log-probs, hidden states, sampling, consistency scores (GPU)
src/evaluate.py   detectors, bootstrap CIs, cross-dataset transfer, figures (CPU)
results/          results.json, results.md, figures/
features/         cached features (hidden states are git-ignored, about 300 MB)
```

## Evaluation protocol

- Splits are made by **question** (60/20/20), so the correct and hallucinated answer to the same question never cross splits.
- Probe layer, regularisation strength and decision thresholds are chosen on **validation**. Test is used once.
- The fusion model is trained on **out-of-fold** probe scores to avoid in-sample leakage.
- AUROC is reported with a 1000-sample bootstrap 95% CI.
- An **answer-length-only** baseline is included, because HaluEval's correct answers are much shorter than its hallucinated ones. Any detector should be read against it.
