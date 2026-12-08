"""Run the LLM once over every (question, answer) pair and cache three kinds of signal:

1. Uncertainty features   - token log-probabilities and entropies of the answer.
2. Hidden states          - the residual-stream vector at the answer's last token, every layer.
3. Sampled answers        - N stochastic answers per question, used for consistency scoring.

Everything is written to features/<dataset>.* so evaluation can be re-run without the GPU.
"""
import json

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from . import config


def load_model():
    tok = AutoTokenizer.from_pretrained(config.MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(config.MODEL_NAME, dtype=torch.float16, device_map="cuda", use_kernels=False
    )
    model.eval()
    return tok, model


def prompt_ids(tok, question: str) -> list[int]:
    messages = [
        {"role": "system", "content": config.SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return tok(text, add_special_tokens=False)["input_ids"]


@torch.no_grad()
def score_answers(tok, model, df: pd.DataFrame, batch_size: int = 16):
    """Return (uncertainty feature table, hidden-state array [n, layers+1, hidden])."""
    feats, hiddens = [], []
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    for start in tqdm(range(0, len(df), batch_size), desc="score"):
        chunk = df.iloc[start : start + batch_size]
        seqs, spans = [], []
        for q, a in zip(chunk["question"], chunk["answer"]):
            p = prompt_ids(tok, q)
            ans = tok(a, add_special_tokens=False)["input_ids"]
            seqs.append(p + ans)
            spans.append((len(p), len(p) + len(ans)))
        L = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
        mask = torch.zeros((len(seqs), L), dtype=torch.long)
        for i, s in enumerate(seqs):  # right padding keeps positions identical to unpadded run
            ids[i, : len(s)] = torch.tensor(s)
            mask[i, : len(s)] = 1
        out = model(input_ids=ids.cuda(), attention_mask=mask.cuda(), output_hidden_states=True)
        logp = torch.log_softmax(out.logits.float(), dim=-1)
        hs = torch.stack(out.hidden_states, dim=1)  # [B, layers+1, L, H]
        for i, (s, e) in enumerate(spans):
            targets = ids[i, s:e].cuda()
            lp_rows = logp[i, s - 1 : e - 1]  # logits at t-1 predict token t
            tok_lp = lp_rows.gather(1, targets[:, None]).squeeze(1)
            ent = -(lp_rows.exp() * lp_rows).sum(-1)
            feats.append(
                {
                    "mean_logprob": tok_lp.mean().item(),
                    "min_logprob": tok_lp.min().item(),
                    "sum_logprob": tok_lp.sum().item(),
                    "mean_entropy": ent.mean().item(),
                    "max_entropy": ent.max().item(),
                    "n_tokens": e - s,
                }
            )
            hiddens.append(hs[i, :, e - 1, :].half().cpu().numpy())
    return pd.DataFrame(feats), np.stack(hiddens)


@torch.no_grad()
def sample_answers(tok, model, questions: list[str], batch_size: int = 16) -> dict[str, list[str]]:
    """Draw N_SAMPLES answers per question with temperature sampling."""
    tok.padding_side = "left"
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    torch.manual_seed(config.SEED)
    result = {}
    for start in tqdm(range(0, len(questions), batch_size), desc="sample"):
        qs = questions[start : start + batch_size]
        seqs = [prompt_ids(tok, q) for q in qs]
        L = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
        mask = torch.zeros((len(seqs), L), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, L - len(s) :] = torch.tensor(s)
            mask[i, L - len(s) :] = 1
        gen = model.generate(
            input_ids=ids.cuda(),
            attention_mask=mask.cuda(),
            do_sample=True,
            temperature=config.SAMPLE_TEMPERATURE,
            top_p=config.SAMPLE_TOP_P,
            max_new_tokens=config.MAX_NEW_TOKENS,
            num_return_sequences=config.N_SAMPLES,
            pad_token_id=pad_id,
        )
        texts = tok.batch_decode(gen[:, L:], skip_special_tokens=True)
        for i, q in enumerate(qs):
            result[q] = [t.strip() for t in texts[i * config.N_SAMPLES : (i + 1) * config.N_SAMPLES]]
    return result


def consistency_scores(df: pd.DataFrame, samples: dict[str, list[str]]) -> pd.DataFrame:
    """SelfCheckGPT-style score: how far the candidate answer is from the model's own samples."""
    from sentence_transformers import SentenceTransformer

    emb = SentenceTransformer(config.EMBED_MODEL_NAME, device="cuda", model_kwargs={"use_kernels": False})
    ans_vec = emb.encode(df["answer"].tolist(), normalize_embeddings=True, batch_size=64)
    uniq = list(samples.keys())
    flat = [s for q in uniq for s in samples[q]]
    flat_vec = emb.encode(flat, normalize_embeddings=True, batch_size=64)
    by_q = {q: flat_vec[i * config.N_SAMPLES : (i + 1) * config.N_SAMPLES] for i, q in enumerate(uniq)}
    mean_sim, max_sim = [], []
    for v, q in zip(ans_vec, df["question"]):
        sims = by_q[q] @ v
        mean_sim.append(float(sims.mean()))
        max_sim.append(float(sims.max()))
    return pd.DataFrame({"consistency_mean_sim": mean_sim, "consistency_max_sim": max_sim})


def run(df: pd.DataFrame, name: str, tok, model) -> None:
    config.FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    unc, hid = score_answers(tok, model, df)
    tok.padding_side = "right"
    samples = sample_answers(tok, model, df["question"].unique().tolist())
    tok.padding_side = "right"
    cons = consistency_scores(df, samples)
    table = pd.concat([df.reset_index(drop=True), unc, cons], axis=1)
    table.to_csv(config.FEATURE_DIR / f"{name}_features.csv", index=False)
    np.save(config.FEATURE_DIR / f"{name}_hidden.npy", hid)
    with open(config.FEATURE_DIR / f"{name}_samples.json", "w", encoding="utf-8") as f:
        json.dump(samples, f, ensure_ascii=False, indent=1)
    print(f"[{name}] {len(table)} rows, hidden {hid.shape}")
