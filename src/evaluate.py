"""Evaluate every detector on cached features. CPU only; no LLM calls.

Protocol
- Splits are by question (60/20/20). Layer choice, regularisation and decision
  thresholds are picked on validation only; test is touched once per detector.
- AUROC is the main metric (threshold-free). 95% CIs come from a bootstrap over test examples.
- Score direction: higher score = more likely hallucinated.
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config
from .data import split_by_question

C_GRID = [0.001, 0.01, 0.1, 1.0]
UNC_COLS = ["mean_logprob", "min_logprob", "mean_entropy", "max_entropy"]
CONS_COLS = ["consistency_mean_sim", "consistency_max_sim"]


# ---------------------------------------------------------------- helpers
def load(name):
    df = pd.read_csv(config.FEATURE_DIR / f"{name}_features.csv")
    hid = np.load(config.FEATURE_DIR / f"{name}_hidden.npy").astype(np.float32)
    df["split"] = split_by_question(df)
    return df, hid


def bootstrap_ci(y, s, n=config.N_BOOTSTRAP, seed=config.SEED):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < 2:
            continue
        vals.append(roc_auc_score(y[i], s[i]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def best_threshold(y, s):
    """Threshold maximising accuracy on validation."""
    cand = np.unique(s)
    accs = [accuracy_score(y, s >= t) for t in cand]
    return float(cand[int(np.argmax(accs))])


def report(y_val, s_val, y_te, s_te):
    t = best_threshold(y_val, s_val)
    lo, hi = bootstrap_ci(y_te, s_te)
    pred = s_te >= t
    return {
        "auroc": float(roc_auc_score(y_te, s_te)),
        "auroc_ci95": [lo, hi],
        "auprc": float(average_precision_score(y_te, s_te)),
        "accuracy": float(accuracy_score(y_te, pred)),
        "f1": float(f1_score(y_te, pred)),
    }


def fit_lr(X, y, X_val, y_val):
    """Logistic regression with C chosen on validation AUROC."""
    best = None
    for c in C_GRID:
        m = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000))
        m.fit(X, y)
        auc = roc_auc_score(y_val, m.decision_function(X_val))
        if best is None or auc > best[0]:
            best = (auc, c, m)
    return best[2], best[1]


def layer_sweep(hid, y, tr, va):
    aucs = []
    for layer in range(hid.shape[1]):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=2000))
        m.fit(hid[tr, layer], y[tr])
        aucs.append(roc_auc_score(y[va], m.decision_function(hid[va, layer])))
    return np.array(aucs)


def oof_probe_scores(X, y, groups, c, n_splits=5):
    """Out-of-fold probe scores on train, so the fusion model never sees in-sample probe outputs."""
    out = np.zeros(len(y))
    for a, b in GroupKFold(n_splits=n_splits).split(X, y, groups):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000))
        m.fit(X[a], y[a])
        out[b] = m.decision_function(X[b])
    return out


def unsup_scores(df):
    """Training-free scores, oriented so higher = more suspicious."""
    return {
        "Neg. mean log-prob": -df["mean_logprob"].values,
        "Neg. min log-prob": -df["min_logprob"].values,
        "Mean token entropy": df["mean_entropy"].values,
        "Sampling inconsistency (mean)": -df["consistency_mean_sim"].values,
        "Sampling inconsistency (max)": -df["consistency_max_sim"].values,
    }


# ---------------------------------------------------------------- in-domain
def evaluate_in_domain(name):
    df, hid = load(name)
    y = df["label"].values
    tr, va, te = ((df["split"] == s).values for s in ("train", "val", "test"))
    res, curves = {}, {}

    # 1. Answer-length baseline (exposes dataset artefacts)
    X_len = df[["n_tokens"]].values.astype(float)
    m, _ = fit_lr(X_len[tr], y[tr], X_len[va], y[va])
    s = m.decision_function(X_len)
    res["Answer length only (baseline)"] = report(y[va], s[va], y[te], s[te])

    # 2. Training-free uncertainty and consistency scores
    for k, s in unsup_scores(df).items():
        res[k] = report(y[va], s[va], y[te], s[te])
        curves[k] = s

    # 3. Internal-state probe (SAPLMA-style); layer picked on validation
    aucs = layer_sweep(hid, y, tr, va)
    layer = int(np.argmax(aucs))
    probe, c = fit_lr(hid[tr, layer], y[tr], hid[va, layer], y[va])
    s_probe = probe.decision_function(hid[:, layer])
    res["Hidden-state probe"] = report(y[va], s_probe[va], y[te], s_probe[te])
    res["Hidden-state probe"].update({"layer": layer, "C": c})
    curves["Hidden-state probe"] = s_probe

    # 4. Proposed hybrid: probe + uncertainty + consistency (length deliberately excluded)
    oof = oof_probe_scores(hid[tr, layer], y[tr], df.loc[tr, "qid"].values, c)
    fused_X = df[UNC_COLS + CONS_COLS].values.astype(float)
    Xtr = np.column_stack([oof, fused_X[tr]])
    Xall = np.column_stack([s_probe, fused_X])
    fuser, cf = fit_lr(Xtr, y[tr], Xall[va], y[va])
    s_hyb = fuser.decision_function(Xall)
    res["Hybrid (ours)"] = report(y[va], s_hyb[va], y[te], s_hyb[te])
    res["Hybrid (ours)"]["C"] = cf
    curves["Hybrid (ours)"] = s_hyb

    # 5. Ablation: hybrid without the probe (black-box-ish signals only)
    m, _ = fit_lr(fused_X[tr], y[tr], fused_X[va], y[va])
    s = m.decision_function(fused_X)
    res["Ablation: uncertainty + consistency (no probe)"] = report(y[va], s[va], y[te], s[te])

    meta = {
        "n_examples": int(len(df)),
        "n_test": int(te.sum()),
        "positive_rate": float(y.mean()),
        "mean_answer_tokens_correct": float(df.loc[y == 0, "n_tokens"].mean()),
        "mean_answer_tokens_hallucinated": float(df.loc[y == 1, "n_tokens"].mean()),
        "layer_val_auroc": aucs.tolist(),
    }
    return res, meta, (y[te], {k: v[te] for k, v in curves.items()})


# ---------------------------------------------------------------- transfer
def evaluate_transfer(src, dst):
    """Train probe and hybrid on src (train split), test on dst (test split). No dst labels used for fitting."""
    dfs, hs = load(src)
    dft, ht = load(dst)
    ys, yt = dfs["label"].values, dft["label"].values
    tr, va = (dfs["split"] == "train").values, (dfs["split"] == "val").values
    te = (dft["split"] == "test").values

    layer = int(np.argmax(layer_sweep(hs, ys, tr, va)))
    probe, c = fit_lr(hs[tr, layer], ys[tr], hs[va, layer], ys[va])
    res = {}
    s_src = probe.decision_function(hs[:, layer])
    s_dst = probe.decision_function(ht[:, layer])
    res["Hidden-state probe"] = report(ys[va], s_src[va], yt[te], s_dst[te])
    res["Hidden-state probe"]["layer"] = layer

    oof = oof_probe_scores(hs[tr, layer], ys[tr], dfs.loc[tr, "qid"].values, c)
    Fs = dfs[UNC_COLS + CONS_COLS].values.astype(float)
    Ft = dft[UNC_COLS + CONS_COLS].values.astype(float)
    fuser, _ = fit_lr(np.column_stack([oof, Fs[tr]]), ys[tr], np.column_stack([s_src[va], Fs[va]]), ys[va])
    h_src = fuser.decision_function(np.column_stack([s_src, Fs]))
    h_dst = fuser.decision_function(np.column_stack([s_dst, Ft]))
    res["Hybrid (ours)"] = report(ys[va], h_src[va], yt[te], h_dst[te])

    # Training-free scores need no source data; listed for comparison on the same dst test set
    for k in ("Neg. mean log-prob", "Sampling inconsistency (mean)"):
        s = unsup_scores(dft)[k]
        res[k + " (training-free)"] = {
            "auroc": float(roc_auc_score(yt[te], s[te])),
            "auroc_ci95": list(bootstrap_ci(yt[te], s[te])),
        }
    return res


# ---------------------------------------------------------------- controls
def length_matched_auroc(y, s, length):
    """AUROC over (hallucinated, correct) pairs that have the *same* answer length in tokens.

    Equivalent to a length-stratified AUROC: a detector that only reads length scores 0.5 here.
    """
    num, den = 0.0, 0
    for L in np.unique(length):
        m = length == L
        pos, neg = s[m & (y == 1)], s[m & (y == 0)]
        if len(pos) == 0 or len(neg) == 0:
            continue
        diff = pos[:, None] - neg[None, :]
        num += (diff > 0).sum() + 0.5 * (diff == 0).sum()
        den += diff.size
    return (num / den if den else float("nan")), den


def length_matched_ci(y, s, length, n=config.N_BOOTSTRAP, seed=config.SEED):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        v, d = length_matched_auroc(y[i], s[i], length[i])
        if d:
            vals.append(v)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def probe_scores(hid, y, tr, va, layer):
    m, _ = fit_lr(hid[tr, layer], y[tr], hid[va, layer], y[va])
    return m


def controls():
    """Is the probe reading truthfulness, or just answer form?

    (a) Length-matched AUROC: only compare answers of identical token length.
    (b) Embedding-layer probe (layer 0): sees tokens but no contextual processing,
        so whatever it achieves is a surface-form ceiling.
    """
    out = {}
    halu, h_hid = load("halueval")
    tqa, t_hid = load("truthfulqa")

    def split(df):
        return ((df["split"] == s).values for s in ("train", "val", "test"))

    for name, df, hid in (("halueval", halu, h_hid), ("truthfulqa", tqa, t_hid)):
        y = df["label"].values
        tr, va, te = split(df)
        L = df["n_tokens"].values
        best = int(np.argmax(layer_sweep(hid, y, tr, va)))
        rows = {}
        for label, layer in ((f"Probe, best layer ({best})", best), ("Probe, layer 0 (embeddings only)", 0)):
            s = probe_scores(hid, y, tr, va, layer).decision_function(hid[:, layer])
            lm, pairs = length_matched_auroc(y[te], s[te], L[te])
            rows[label] = {
                "auroc": float(roc_auc_score(y[te], s[te])),
                "length_matched_auroc": float(lm),
                "length_matched_ci95": length_matched_ci(y[te], s[te], L[te]),
                "matched_pairs": int(pairs),
            }
        out[f"{name}_in_domain_test"] = rows

    # Transfer TruthfulQA -> HaluEval: no HaluEval data is used for fitting, so all 2000 HaluEval rows are unseen.
    yt, ys = halu["label"].values, tqa["label"].values
    tr, va, _ = split(tqa)
    L = halu["n_tokens"].values
    rows = {}
    best = int(np.argmax(layer_sweep(t_hid, ys, tr, va)))
    for label, layer in ((f"Probe trained on TruthfulQA, layer {best}", best), ("Probe trained on TruthfulQA, layer 0", 0)):
        s = probe_scores(t_hid, ys, tr, va, layer).decision_function(h_hid[:, layer])
        lm, pairs = length_matched_auroc(yt, s, L)
        rows[label] = {
            "auroc": float(roc_auc_score(yt, s)),
            "length_matched_auroc": float(lm),
            "length_matched_ci95": length_matched_ci(yt, s, L),
            "matched_pairs": int(pairs),
        }
    for k, s in unsup_scores(halu).items():
        lm, pairs = length_matched_auroc(yt, s, L)
        rows[k + " (training-free)"] = {
            "auroc": float(roc_auc_score(yt, s)),
            "length_matched_auroc": float(lm),
            "length_matched_ci95": length_matched_ci(yt, s, L),
            "matched_pairs": int(pairs),
        }
    out["transfer_truthfulqa_to_halueval_all_rows"] = rows
    return out


def fmt_controls(ctrl):
    lines = []
    for section, rows in ctrl.items():
        lines += [f"### {section}", "", "| Detector | AUROC | Length-matched AUROC [95% CI] | Matched pairs |", "|---|---|---|---|"]
        for k, v in rows.items():
            ci = v["length_matched_ci95"]
            lines.append(
                f"| {k} | {v['auroc']:.3f} | {v['length_matched_auroc']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] | {v['matched_pairs']} |"
            )
        lines.append("")
    return lines


# ---------------------------------------------------------------- outputs
def fmt_table(res, cols=("auroc", "auprc", "accuracy", "f1")):
    head = "| Detector | AUROC [95% CI] | " + " | ".join(c.upper() for c in cols[1:]) + " |"
    sep = "|---|---|" + "---|" * (len(cols) - 1)
    lines = [head, sep]
    for k, v in res.items():
        ci = v.get("auroc_ci95")
        auc = f"{v['auroc']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"
        rest = " | ".join(f"{v[c]:.3f}" if c in v else "-" for c in cols[1:])
        lines.append(f"| {k} | {auc} | {rest} |")
    return "\n".join(lines)


def plot_layers(metas):
    plt.figure(figsize=(6, 3.5))
    for name, meta in metas.items():
        plt.plot(meta["layer_val_auroc"], marker="o", ms=3, label=name)
    plt.xlabel("Layer (0 = embeddings)")
    plt.ylabel("Validation AUROC")
    plt.title("Hidden-state probe accuracy by layer")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(config.FIG_DIR / "layer_sweep.png", dpi=200)
    plt.close()


def plot_roc(name, y, curves):
    plt.figure(figsize=(4.5, 4.5))
    for k in ("Neg. mean log-prob", "Sampling inconsistency (mean)", "Hidden-state probe", "Hybrid (ours)"):
        fpr, tpr, _ = roc_curve(y, curves[k])
        plt.plot(fpr, tpr, label=f"{k} ({roc_auc_score(y, curves[k]):.3f})")
    plt.plot([0, 1], [0, 1], "k--", lw=0.8)
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title(f"ROC on {name} test split")
    plt.legend(fontsize=7, loc="lower right")
    plt.tight_layout()
    plt.savefig(config.FIG_DIR / f"roc_{name}.png", dpi=200)
    plt.close()


def main():
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    out, metas, md = {"model": config.MODEL_NAME}, {}, []
    for name in ("halueval", "truthfulqa"):
        res, meta, (y, curves) = evaluate_in_domain(name)
        out[name] = {"results": res, "meta": meta}
        metas[name] = meta
        plot_roc(name, y, curves)
        md += [f"## In-domain: {name}", "", f"n = {meta['n_examples']} (test {meta['n_test']}), "
               f"mean answer tokens correct/hallucinated = {meta['mean_answer_tokens_correct']:.1f}/"
               f"{meta['mean_answer_tokens_hallucinated']:.1f}", "", fmt_table(res), ""]
    plot_layers(metas)
    for src, dst in (("halueval", "truthfulqa"), ("truthfulqa", "halueval")):
        res = evaluate_transfer(src, dst)
        out[f"transfer_{src}_to_{dst}"] = res
        md += [f"## Transfer: train {src} -> test {dst}", "", fmt_table(res), ""]
    ctrl = controls()
    out["controls"] = ctrl
    md += ["## Controls: is the probe reading truthfulness or answer form?", ""] + fmt_controls(ctrl)
    (config.RESULTS_DIR / "results.json").write_text(json.dumps(out, indent=2))
    (config.RESULTS_DIR / "results.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
