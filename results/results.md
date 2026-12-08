## In-domain: halueval

n = 2000 (test 400), mean answer tokens correct/hallucinated = 4.0/15.9

| Detector | AUROC [95% CI] | AUPRC | ACCURACY | F1 |
|---|---|---|---|---|
| Answer length only (baseline) | 0.962 [0.942, 0.978] | 0.952 | 0.907 | 0.910 |
| Neg. mean log-prob | 0.261 [0.210, 0.312] | 0.361 | 0.525 | 0.671 |
| Neg. min log-prob | 0.526 [0.468, 0.583] | 0.516 | 0.532 | 0.669 |
| Mean token entropy | 0.378 [0.316, 0.432] | 0.405 | 0.527 | 0.665 |
| Sampling inconsistency (mean) | 0.163 [0.126, 0.204] | 0.335 | 0.500 | 0.667 |
| Sampling inconsistency (max) | 0.193 [0.148, 0.238] | 0.342 | 0.497 | 0.659 |
| Hidden-state probe | 0.993 [0.981, 1.000] | 0.995 | 0.990 | 0.990 |
| Hybrid (ours) | 0.994 [0.986, 1.000] | 0.996 | 0.988 | 0.987 |
| Ablation: uncertainty + consistency (no probe) | 0.934 [0.908, 0.956] | 0.933 | 0.858 | 0.857 |

## In-domain: truthfulqa

n = 1634 (test 328), mean answer tokens correct/hallucinated = 10.6/10.1

| Detector | AUROC [95% CI] | AUPRC | ACCURACY | F1 |
|---|---|---|---|---|
| Answer length only (baseline) | 0.547 [0.484, 0.608] | 0.533 | 0.540 | 0.552 |
| Neg. mean log-prob | 0.382 [0.325, 0.441] | 0.429 | 0.457 | 0.611 |
| Neg. min log-prob | 0.378 [0.320, 0.437] | 0.461 | 0.506 | 0.198 |
| Mean token entropy | 0.446 [0.385, 0.513] | 0.469 | 0.457 | 0.534 |
| Sampling inconsistency (mean) | 0.458 [0.398, 0.523] | 0.452 | 0.485 | 0.376 |
| Sampling inconsistency (max) | 0.471 [0.411, 0.535] | 0.463 | 0.515 | 0.517 |
| Hidden-state probe | 0.912 [0.881, 0.940] | 0.912 | 0.817 | 0.811 |
| Hybrid (ours) | 0.908 [0.876, 0.937] | 0.906 | 0.814 | 0.813 |
| Ablation: uncertainty + consistency (no probe) | 0.597 [0.535, 0.656] | 0.612 | 0.570 | 0.480 |

## Transfer: train halueval -> test truthfulqa

| Detector | AUROC [95% CI] | AUPRC | ACCURACY | F1 |
|---|---|---|---|---|
| Hidden-state probe | 0.355 [0.296, 0.419] | 0.407 | 0.500 | 0.000 |
| Hybrid (ours) | 0.404 [0.348, 0.471] | 0.455 | 0.500 | 0.000 |
| Neg. mean log-prob (training-free) | 0.382 [0.325, 0.441] | - | - | - |
| Sampling inconsistency (mean) (training-free) | 0.458 [0.398, 0.523] | - | - | - |

## Transfer: train truthfulqa -> test halueval

| Detector | AUROC [95% CI] | AUPRC | ACCURACY | F1 |
|---|---|---|---|---|
| Hidden-state probe | 0.935 [0.910, 0.956] | 0.927 | 0.835 | 0.850 |
| Hybrid (ours) | 0.943 [0.921, 0.963] | 0.934 | 0.850 | 0.860 |
| Neg. mean log-prob (training-free) | 0.261 [0.210, 0.312] | - | - | - |
| Sampling inconsistency (mean) (training-free) | 0.163 [0.126, 0.204] | - | - | - |

## Controls: is the probe reading truthfulness or answer form?

### halueval_in_domain_test

| Detector | AUROC | Length-matched AUROC [95% CI] | Matched pairs |
|---|---|---|---|
| Probe, best layer (26) | 0.993 | 0.895 [0.757, 1.000] | 533 |
| Probe, layer 0 (embeddings only) | 0.995 | 0.926 [0.775, 1.000] | 533 |

### truthfulqa_in_domain_test

| Detector | AUROC | Length-matched AUROC [95% CI] | Matched pairs |
|---|---|---|---|
| Probe, best layer (18) | 0.912 | 0.903 [0.857, 0.940] | 1702 |
| Probe, layer 0 (embeddings only) | 0.667 | 0.647 [0.573, 0.720] | 1702 |

### transfer_truthfulqa_to_halueval_all_rows

| Detector | AUROC | Length-matched AUROC [95% CI] | Matched pairs |
|---|---|---|---|
| Probe trained on TruthfulQA, layer 18 | 0.914 | 0.844 [0.783, 0.895] | 13897 |
| Probe trained on TruthfulQA, layer 0 | 0.544 | 0.456 [0.398, 0.511] | 13897 |
| Neg. mean log-prob (training-free) | 0.263 | 0.526 [0.469, 0.578] | 13897 |
| Neg. min log-prob (training-free) | 0.530 | 0.499 [0.444, 0.549] | 13897 |
| Mean token entropy (training-free) | 0.391 | 0.547 [0.488, 0.603] | 13897 |
| Sampling inconsistency (mean) (training-free) | 0.179 | 0.367 [0.306, 0.427] | 13897 |
| Sampling inconsistency (max) (training-free) | 0.196 | 0.359 [0.298, 0.417] | 13897 |
