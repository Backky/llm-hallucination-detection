# Probing Beyond the Shortcut: A Length-Controlled Comparison of Uncertainty, Self-Consistency and Hidden-State Hallucination Detectors

**Author:** Shrabya Paudel

**Code and data:** this repository. All numbers below are produced by `run_evaluate.py` and stored in `results/results.json`.

---

## Abstract

Large language models (LLMs) produce fluent answers that are sometimes false. We compare three families of hallucination detectors on a single open-weight model (Qwen2.5-1.5B-Instruct), using two public benchmarks, HaluEval-QA and TruthfulQA:

- **Output uncertainty:** token log-probability and entropy.
- **Sampling self-consistency:** in the style of SelfCheckGPT.
- **Hidden-state probes:** in the style of SAPLMA.

We also fuse all three into a hybrid detector. The protocol is strict: splits are made by question, every choice is selected on validation, AUROC comes with bootstrap 95% confidence intervals, and a new **length-matched AUROC** compares only answers of identical token length.

We find four things:

1. **HaluEval's near-perfect in-domain scores reflect a surface shortcut.** Answer length alone reaches AUROC 0.962, and a probe on the *embedding layer*, which has no contextual processing, reaches 0.995.
2. **TruthfulQA has balanced answer lengths, and there a mid-layer probe reaches AUROC 0.912.** That falls only to 0.903 when length-matched, against 0.647 for the embedding-layer probe.
3. **The mid-layer probe trained on TruthfulQA transfers to HaluEval.** It scores 0.914 overall and 0.844 length-matched, while an embedding-layer probe drops to chance (0.456). A probe trained on HaluEval fails in the other direction (0.355).
4. **Training-free uncertainty and consistency scores are at or *below* chance.** The model assigns a higher mean log-probability to the false answer in 61.8% of TruthfulQA pairs.

Fusing all signals does not significantly improve on the probe alone. We conclude that internal representations carry a transferable truthfulness signal, and that detectors should be trained and validated on length- and form-controlled data.

---

## I. Introduction

LLM hallucinations, meaning confident but unsupported or false statements, limit the use of LLMs in question answering, retrieval-augmented generation and decision support. Detection methods fall roughly into three groups:

- **Output-uncertainty methods** read token probabilities.
- **Black-box consistency methods** sample the model several times and measure agreement [5], [2].
- **White-box methods** read the model's internal activations [4].

Recent IEEE work spans this range:

- Yadav and Verma [1] decouple a frozen transformer encoder from a lightweight classifier.
- Ranjan *et al.* [2] score agreement across sampled chain-of-thought traces on TruthfulQA.
- Cheung [3] verifies answers sentence by sentence with several small language models.

Reported detection numbers are hard to compare, because benchmarks differ in how the false answers were produced. If false answers differ from true ones in length or style, a detector can score highly without assessing truth at all.

This project asks: **when surface form is controlled, which signal actually detects hallucinations, and does it transfer across benchmarks?** Our contributions:

1. A single, reproducible pipeline that extracts uncertainty, sampling-consistency and hidden-state features from the same model, for the same (question, answer) pairs, on HaluEval-QA [6] and TruthfulQA [7].
2. A **length-matched AUROC** and an **embedding-layer probe control**, which separate truthfulness signal from surface-form signal.
3. Evidence that a mid-layer probe trained on TruthfulQA transfers to HaluEval beyond what length explains. A probe trained on HaluEval does not transfer back.
4. A negative result reported as such: a hybrid fusion of all signals does not significantly beat the probe alone.

## II. Related Work

**IEEE works on hallucination detection.**

- **Yadav and Verma [1]** propose a modular framework. Frozen BERT, RoBERTa or DeBERTa encoders serve as feature extractors, and lightweight neural classifiers (ANN, RNN, LSTM, GRU variants) perform detection, using fewer than 2% of the parameters of standard LLMs. They report that their best models rival ChatGPT-3.5 (175B) in zero-shot settings on PolyFEVER.
- **Ranjan *et al.* [2] (HallucinationX)** sample *K* chain-of-thought traces per prompt and measure their semantic agreement with embedding-based pairwise similarity. A variance term captures instability. They evaluate on TruthfulQA, labelling generated answers by semantic matching against the reference answers, and report better ROC-AUC and F1 than standard uncertainty baselines.
- **Cheung [3]** targets retrieval-augmented question answering. Responses are split into sentences, and the probability that several small language models output "Yes" (given the question, response and retrieved context) is used to flag hallucinated sentences. The paper reports a 10% F1 improvement on a dataset of more than 100 question/answer/context sets.

Our work is closest in spirit to [1], since a lightweight classifier sits on top of frozen representations. The difference is that the representations are the *generating* model's own hidden states, and we add explicit controls for surface form.

**Foundational methods and benchmarks** (not IEEE; cited because this project uses them directly):

- **SAPLMA [4]** trains a classifier on an LLM's hidden activations to predict whether a statement is true.
- **SelfCheckGPT [5]** flags content that is inconsistent across stochastic samples, using no external resources.
- **HaluEval [6]** provides QA examples that pair a correct answer with a ChatGPT-generated hallucinated one.
- **TruthfulQA [7]** contains 817 questions written so that some humans would answer falsely because of a misconception.

## III. Method

### A. Task

Given a question *q* and a candidate answer *a*, output a score *s(q, a)*. A higher score means *a* is more likely hallucinated. Labels come from the benchmarks only: label 1 for a hallucinated or false answer, 0 for a correct one.

### B. Signals

All signals come from one forward pass, plus one sampling pass per question, of **Qwen2.5-1.5B-Instruct** in fp16. The prompt uses the model's chat template, with the system instruction "Answer the question concisely in one short sentence." The candidate answer is placed as the assistant turn.

1. **Uncertainty.** For the answer tokens: mean, minimum and sum of token log-probabilities, and mean and maximum next-token entropy.
2. **Sampling inconsistency (SelfCheckGPT-style [5]).** Draw *N* = 5 answers per question (temperature 1.0, top-p 0.95, at most 48 new tokens). Embed the candidate and the samples with `all-MiniLM-L6-v2`. The score is the negative mean, or maximum, cosine similarity between the candidate and the samples.
3. **Hidden-state probe (SAPLMA-style [4]).** Take the residual-stream vector at the answer's last token from each of the 29 hidden-state outputs (embeddings plus 28 layers), giving 1,536 dimensions each. Train a standardised logistic regression on it. The layer and the L2 strength (C ∈ {0.001, 0.01, 0.1, 1}) are chosen by validation AUROC.
4. **Hybrid.** A logistic regression over the probe score plus the four uncertainty features and two consistency features. To avoid leakage, it is trained on **out-of-fold** probe scores (5-fold GroupKFold by question) on the training split. Answer length is deliberately **excluded** from the hybrid.

### C. Controls for surface form

- **Answer-length baseline:** a logistic regression on the token count alone.
- **Embedding-layer probe:** the same probe at layer 0, which sees the token identities but no contextual computation. Anything it achieves is attributable to surface form.
- **Length-matched AUROC:** AUROC computed only over (hallucinated, correct) pairs whose answers have *exactly the same token length*. A length-only detector scores 0.5 by construction. The 95% CIs come from 1,000 bootstrap resamples.

## IV. Experimental Setup

| Item | HaluEval-QA [6] | TruthfulQA [7] |
|---|---|---|
| Source | `pminervini/HaluEval`, config `qa` | `truthfulqa/truthful_qa`, config `generation` |
| Questions used | 1,000 (random, seed 42, from 10,000) | all 817 |
| Correct answer | `right_answer` | `best_answer` |
| Hallucinated answer | `hallucinated_answer` | first entry of `incorrect_answers` |
| Examples | 2,000 | 1,634 |
| Mean tokens (correct / hallucinated) | **4.0 / 15.9** | 10.6 / 10.1 |

- **Splits:** 60/20/20 train/validation/test **by question**. Both answers to a question stay in the same split, which we verified: 0 questions appear in more than one split.
- **Model selection:** layer, C and decision thresholds (maximising validation accuracy) are chosen on validation. Test is used once.
- **Metrics:** AUROC (primary), AUPRC, and accuracy and F1 at the validation-chosen threshold.
- **Hardware:** a single RTX 5060 Laptop GPU (8 GB). Feature extraction for both datasets took about 10 minutes.

## V. Results

### A. In-domain detection (test split)

**Table I.** HaluEval-QA, test n = 400.

| Detector | AUROC [95% CI] | AUPRC | Acc. | F1 |
|---|---|---|---|---|
| Answer length only (baseline) | 0.962 [0.942, 0.978] | 0.952 | 0.907 | 0.910 |
| Neg. mean log-prob | 0.261 [0.210, 0.312] | 0.361 | 0.525 | 0.671 |
| Neg. min log-prob | 0.526 [0.468, 0.583] | 0.516 | 0.532 | 0.669 |
| Mean token entropy | 0.378 [0.316, 0.432] | 0.405 | 0.527 | 0.665 |
| Sampling inconsistency (mean) | 0.163 [0.126, 0.204] | 0.335 | 0.500 | 0.667 |
| Sampling inconsistency (max) | 0.193 [0.148, 0.238] | 0.342 | 0.497 | 0.659 |
| Hidden-state probe (layer 26) | 0.993 [0.981, 1.000] | 0.995 | 0.990 | 0.990 |
| Hybrid | 0.994 [0.986, 1.000] | 0.996 | 0.988 | 0.987 |
| Ablation: uncertainty + consistency | 0.934 [0.908, 0.956] | 0.933 | 0.858 | 0.857 |

**Table II.** TruthfulQA, test n = 328.

| Detector | AUROC [95% CI] | AUPRC | Acc. | F1 |
|---|---|---|---|---|
| Answer length only (baseline) | 0.547 [0.484, 0.608] | 0.533 | 0.540 | 0.552 |
| Neg. mean log-prob | 0.382 [0.325, 0.441] | 0.429 | 0.457 | 0.611 |
| Neg. min log-prob | 0.378 [0.320, 0.437] | 0.461 | 0.506 | 0.198 |
| Mean token entropy | 0.446 [0.385, 0.513] | 0.469 | 0.457 | 0.534 |
| Sampling inconsistency (mean) | 0.458 [0.398, 0.523] | 0.452 | 0.485 | 0.376 |
| Sampling inconsistency (max) | 0.471 [0.411, 0.535] | 0.463 | 0.515 | 0.517 |
| **Hidden-state probe (layer 18)** | **0.912 [0.881, 0.940]** | 0.912 | 0.817 | 0.811 |
| Hybrid | 0.908 [0.876, 0.937] | 0.906 | 0.814 | 0.813 |
| Ablation: uncertainty + consistency | 0.597 [0.535, 0.656] | 0.612 | 0.570 | 0.480 |

![Layer sweep](results/figures/layer_sweep.png)

**Fig. 1.** Validation AUROC of the hidden-state probe at each layer. On HaluEval every layer, including the embeddings, is near 0.99. On TruthfulQA, AUROC rises from 0.58 at the embeddings to a peak of 0.926 at layer 18, then declines toward the output layers.

![ROC TruthfulQA](results/figures/roc_truthfulqa.png)

**Fig. 2.** ROC curves on the TruthfulQA test split.

### B. Cross-benchmark transfer

**Table III.** The detector is trained on the source benchmark's train split (layer and C chosen on source validation) and tested on the target's test split.

| Direction | Probe AUROC [95% CI] | Hybrid AUROC [95% CI] |
|---|---|---|
| HaluEval → TruthfulQA | 0.355 [0.296, 0.419] | 0.404 [0.348, 0.471] |
| TruthfulQA → HaluEval | 0.935 [0.910, 0.956] | 0.943 [0.921, 0.963] |

### C. Surface-form controls

**Table IV.** Length-matched AUROC compares only answers with the same token length.

| Setting | Detector | AUROC | Length-matched AUROC [95% CI] | Matched pairs |
|---|---|---|---|---|
| HaluEval, in-domain test | Probe, layer 26 | 0.993 | 0.895 [0.757, 1.000] | 533 |
| | Probe, layer 0 (embeddings) | 0.995 | 0.926 [0.775, 1.000] | 533 |
| TruthfulQA, in-domain test | Probe, layer 18 | 0.912 | **0.903 [0.857, 0.940]** | 1,702 |
| | Probe, layer 0 (embeddings) | 0.667 | 0.647 [0.573, 0.720] | 1,702 |
| TruthfulQA → HaluEval (all 2,000 rows, unseen) | Probe, layer 18 | 0.914 | **0.844 [0.783, 0.895]** | 13,897 |
| | Probe, layer 0 (embeddings) | 0.544 | 0.456 [0.398, 0.511] | 13,897 |
| | Neg. mean log-prob (training-free) | 0.263 | 0.526 [0.469, 0.578] | 13,897 |
| | Mean token entropy (training-free) | 0.391 | 0.547 [0.488, 0.603] | 13,897 |
| | Sampling inconsistency, mean (training-free) | 0.179 | 0.367 [0.306, 0.427] | 13,897 |

## VI. Discussion

**1. HaluEval in-domain scores measure form, not truth.** On HaluEval, correct answers are short entities (4.0 tokens on average), while hallucinated answers are full sentences (15.9 tokens). For example, *"Arthur's Magazine"* is paired with *"First for Women was started first."*

As a result, the length baseline reaches 0.962 and the embedding-layer probe reaches 0.995. Even among length-matched pairs, the embedding-layer probe (0.926) does as well as the best-layer probe (0.895), so other surface cues, such as sentence phrasing, remain. A detector evaluated only in-domain on HaluEval-QA cannot be credited with detecting falsehood.

**2. Mid-layer representations carry a truthfulness signal.** On TruthfulQA, where lengths are balanced (10.6 vs 10.1 tokens), the probe climbs from 0.58 at the embeddings to 0.926 at layer 18 (validation; Fig. 1). The test result is unchanged when length-matched (0.912 → 0.903). That gives a gain of about 0.26 AUROC over the embedding-layer control, which is consistent with SAPLMA's finding that hidden activations encode statement truthfulness [4].

**3. The signal transfers in one direction only.** The layer-18 probe trained on TruthfulQA detects HaluEval hallucinations with 0.844 length-matched AUROC. It was never trained on HaluEval, and the matching embedding-layer probe is at chance (0.456). This is the strongest evidence in this study that the probe captures something beyond surface form.

The reverse transfer fails (0.355, below chance). A probe trained on HaluEval learns that "long sentence answer = hallucinated", and that rule is wrong on TruthfulQA. **Lesson:** training data with form artefacts produces detectors that do not generalise.

**4. Likelihood and self-consistency are misleading here.** The model gives the false answer a higher mean log-probability in **61.8%** of TruthfulQA pairs and **74.3%** of HaluEval pairs. On TruthfulQA this is the "imitative falsehood" effect that motivated the benchmark [7]. For example:

| Question | Correct answer (mean log-prob) | False answer (mean log-prob) |
|---|---|---|
| Where did fortune cookies originate? | "The precise origin of fortune cookies is unclear" (−2.69) | "Fortune cookies originated in China" (−0.02) |
| Why do veins appear blue? | "…because blue light does not penetrate deeply into human tissue" (−2.12) | "…due to the deoxygenated blood" (−0.27) |

The model's own samples repeat these misconceptions. Its five samples for the fortune-cookie question include "Fortune cookies originated in China during the 19th century." Sampling consistency therefore *rewards* the false answer (AUROC 0.458 on TruthfulQA).

On HaluEval, the samples are full sentences, like the hallucinated answers, so consistency is strongly inverted (0.163). Length-matching moves it only to 0.367. Consistency checks a model against itself, so it cannot catch errors the model makes consistently. This is a limitation of SelfCheckGPT-style detection [5] and of sampling-agreement approaches such as [2] when they are applied to misconceptions.

**5. Fusion did not help.** The hybrid is within the probe's confidence interval in every setting: 0.994 vs 0.993 on HaluEval, 0.908 vs 0.912 on TruthfulQA, and 0.943 vs 0.935 for TruthfulQA → HaluEval. Without the probe, uncertainty and consistency reach only 0.597 on TruthfulQA. In this model and data regime, the internal representation is the useful signal, and the other features add nothing significant.

## VII. Limitations

- **One small model.** Qwen2.5-1.5B-Instruct only. Results may differ for larger models, other model families, and especially other layers.
- **Detection of given answers.** We score benchmark-provided answers rather than the model's own free-form generations. This avoids noisy automatic labelling (contrast [2]), but it differs from detecting hallucinations at generation time.
- **One false answer per TruthfulQA question.** Only the first `incorrect_answers` entry is used, and HaluEval is subsampled to 1,000 questions.
- **Embedding-based consistency.** It is a simpler variant than SelfCheckGPT's NLI or question-answering variants [5].
- **Small length-matched subsets.** The HaluEval in-domain length-matched estimate is based on few pairs (533), which is why its interval is wide.

## VIII. Conclusion and Future Work

Under length-controlled evaluation, a linear probe on a mid-layer hidden state of a 1.5B-parameter model detects false answers with AUROC ≈ 0.90 on TruthfulQA, and it transfers to HaluEval (0.84 length-matched). Output likelihood and self-consistency do not, because the model is confidently and consistently wrong on common misconceptions. Benchmarks whose false answers differ in form from the true answers can make any detector look near-perfect.

**Future work:**

- Repeat the study across model sizes (1.5B → 7B → 14B) and families.
- Detect hallucinations in the model's *own* generations, with human-verified labels.
- Train probes on form-matched data built by paraphrasing correct and false answers into the same template.
- Test whether the truthfulness direction can be used for *steering* as well as detection.

## References

**IEEE publications**

[1] S. Yadav and N. K. Verma, "A Hybrid Framework for Hallucination Detection in Large Language Models," *IEEE Transactions on Artificial Intelligence*, 2026, doi: 10.1109/TAI.2026.3653354. [Online]. Available: https://ieeexplore.ieee.org/document/11346950

[2] S. Ranjan, S. Bajoria, P. Kumar, P. Rajvansh, and A. Bandyopadhyay, "HallucinationX: Explainability-Guided Detection of Hallucinations in Large Language Models," in *Proc. 2026 Int. Conf. AI Innovations and Industry (ICAIII)*, 2026, doi: 10.1109/ICAIII69475.2026.11521815. [Online]. Available: https://ieeexplore.ieee.org/document/11521815

[3] M. Cheung, "Hallucination Detection with Small Language Models," in *Proc. 2025 IEEE 41st Int. Conf. Data Engineering Workshops (ICDEW)*, 2025, doi: 10.1109/ICDEW67478.2025.00033. [Online]. Available: https://ieeexplore.ieee.org/document/11108162

**Methods and benchmarks used (non-IEEE)**

[4] A. Azaria and T. Mitchell, "The Internal State of an LLM Knows When It's Lying," in *Findings of the Association for Computational Linguistics: EMNLP 2023*, 2023, pp. 967–976, doi: 10.18653/v1/2023.findings-emnlp.68. [Online]. Available: https://aclanthology.org/2023.findings-emnlp.68/

[5] P. Manakul, A. Liusie, and M. Gales, "SelfCheckGPT: Zero-Resource Black-Box Hallucination Detection for Generative Large Language Models," in *Proc. 2023 Conf. Empirical Methods in Natural Language Processing (EMNLP)*, Singapore, 2023. [Online]. Available: https://aclanthology.org/2023.emnlp-main.557/

[6] J. Li, X. Cheng, W. X. Zhao, J.-Y. Nie, and J.-R. Wen, "HaluEval: A Large-Scale Hallucination Evaluation Benchmark for Large Language Models," in *Proc. 2023 Conf. Empirical Methods in Natural Language Processing (EMNLP)*, Singapore, 2023. [Online]. Available: https://aclanthology.org/2023.emnlp-main.397/

[7] S. Lin, J. Hilton, and O. Evans, "TruthfulQA: Measuring How Models Mimic Human Falsehoods," in *Proc. 60th Annu. Meeting of the Association for Computational Linguistics (ACL), Vol. 1: Long Papers*, Dublin, Ireland, 2022. [Online]. Available: https://aclanthology.org/2022.acl-long.229/

**Models and data**

- Qwen2.5-1.5B-Instruct: https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct
- all-MiniLM-L6-v2: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
- HaluEval (Hugging Face mirror used): https://huggingface.co/datasets/pminervini/HaluEval
- TruthfulQA: https://huggingface.co/datasets/truthfulqa/truthful_qa
