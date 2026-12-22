"""SHAP explanations (shap library, partition explainer with a text masker) on the test set.

Explains the predicted probability of each class. Subword values are summed into
words, which SHAP's additivity permits.
Usage: python explain.py <run_dir> [n_posts]
"""
import json, os, re, sys
import numpy as np
import pandas as pd
import shap
import torch
from transformers import BertForSequenceClassification, BertTokenizerFast

run = sys.argv[1]
test = pd.read_csv(os.path.join(run, "test.csv"))
if len(sys.argv) > 2:
    test = test.head(int(sys.argv[2]))
tok = BertTokenizerFast.from_pretrained(os.path.join(run, "model"))
model = BertForSequenceClassification.from_pretrained(os.path.join(run, "model")).cuda().eval()


def predict(texts):
    enc = tok([str(t) for t in texts], max_length=128, padding=True, truncation=True, return_tensors="pt").to("cuda")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(**enc).logits
    return torch.softmax(logits.float(), -1).cpu().numpy()


def visible(text):  # the part of the post the model actually sees (128 tokens)
    off = tok(text, max_length=128, truncation=True, return_offsets_mapping=True)["offset_mapping"]
    return text[: max(e for _, e in off)]


texts = [visible(t) for t in test.text]
explainer = shap.Explainer(predict, shap.maskers.Text(tok), seed=42)
sv = explainer(texts, max_evals=500, batch_size=128, silent=True)

rows, err = [], []
prob = predict(texts) if len(texts) <= 128 else np.vstack([predict(texts[i:i + 128]) for i in range(0, len(texts), 128)])
for i, text in enumerate(texts):
    vals = np.asarray(sv.values[i])
    err.append(np.abs(vals.sum(0) + np.asarray(sv.base_values[i]) - prob[i]).max())
    pos, words = 0, {}
    spans = [(m.start(), m.end(), m.group()) for m in re.finditer(r"[a-z]+(?:['’][a-z]+)*", text)]
    j = 0
    for piece, v in zip(sv.data[i], vals):
        start = pos + (len(piece) - len(piece.lstrip()))
        pos += len(piece)
        while j < len(spans) and spans[j][1] <= start:
            j += 1
        if j < len(spans) and spans[j][0] <= start < spans[j][1] and piece.strip():
            words.setdefault(j, np.zeros(4))
            words[j] = words[j] + v
    for j, v in words.items():
        rows.append((i, int(test.y[i]), int(prob[i].argmax()), spans[j][2], *v))
df = pd.DataFrame(rows, columns=["post", "true", "pred", "word", "minimum", "mild", "moderate", "severe"])
df.to_csv(os.path.join(run, "shap_words.csv"), index=False)
print("posts", len(texts), "words", len(df), "max additivity error", max(err))
df["modsev"] = df.moderate + df.severe
g = df.groupby("word").agg(posts=("post", "nunique"), n=("post", "size"), mean=("modsev", "mean"),
                           mean_abs=("modsev", lambda x: x.abs().mean()))
print(g[g.posts >= 10].sort_values("mean_abs", ascending=False).head(40).round(4).to_string())
print(g[g.index.isin(["therapy", "ptsd", "burn", "burned", "worn", "healing", "trauma", "useless", "drown", "drowning"])].round(4).to_string())
