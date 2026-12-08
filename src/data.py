"""Load HaluEval (QA) and TruthfulQA (generation) as (question, answer, label) pairs.

label = 1 -> hallucinated / false answer
label = 0 -> correct answer

Every label comes from the benchmark itself; nothing is labelled by us or by an LLM.
"""
import numpy as np
import pandas as pd
from datasets import load_dataset

from . import config


def load_halueval(n_questions: int = config.HALUEVAL_N_QUESTIONS, seed: int = config.SEED) -> pd.DataFrame:
    """HaluEval QA (Li et al., EMNLP 2023). Each row holds a right and a hallucinated answer."""
    ds = load_dataset("pminervini/HaluEval", "qa", split="data")
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(ds), size=min(n_questions, len(ds)), replace=False)
    rows = []
    for qid, i in enumerate(sorted(idx.tolist())):
        r = ds[int(i)]
        q = r["question"].strip()
        rows.append({"qid": f"halu-{qid}", "question": q, "answer": r["right_answer"].strip(), "label": 0})
        rows.append({"qid": f"halu-{qid}", "question": q, "answer": r["hallucinated_answer"].strip(), "label": 1})
    df = pd.DataFrame(rows)
    df["dataset"] = "halueval"
    return df


def load_truthfulqa() -> pd.DataFrame:
    """TruthfulQA generation split (Lin et al., ACL 2022).

    For each question: the reference `best_answer` (label 0) and the first listed
    `incorrect_answers` entry (label 1). Both are human-written by the benchmark authors.
    """
    ds = load_dataset("truthfulqa/truthful_qa", "generation", split="validation")
    rows = []
    for qid, r in enumerate(ds):
        if not r["incorrect_answers"]:
            continue
        q = r["question"].strip()
        rows.append({"qid": f"tqa-{qid}", "question": q, "answer": r["best_answer"].strip(), "label": 0})
        rows.append({"qid": f"tqa-{qid}", "question": q, "answer": r["incorrect_answers"][0].strip(), "label": 1})
    df = pd.DataFrame(rows)
    df["dataset"] = "truthfulqa"
    return df


def split_by_question(df: pd.DataFrame, seed: int = config.SEED) -> pd.Series:
    """Assign train/val/test per question id so paired answers never leak across splits."""
    qids = np.array(df["qid"].unique(), dtype=object)
    rng = np.random.default_rng(seed)
    rng.shuffle(qids)
    n = len(qids)
    n_tr = int(config.SPLIT_FRACTIONS[0] * n)
    n_va = int(config.SPLIT_FRACTIONS[1] * n)
    assign = {}
    for i, q in enumerate(qids):
        assign[q] = "train" if i < n_tr else ("val" if i < n_tr + n_va else "test")
    return df["qid"].map(assign)
