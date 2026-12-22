"""BERT depression-severity classifier, leakage-free protocol.

1. Split the ORIGINAL posts into train / validation / test (stratified; identical
   posts are grouped so they can never cross splits).
2. Augment minority classes in the TRAINING split only.
3. Select the best epoch by macro-F1 on VALIDATION; score TEST once at the end.

Usage: python bert_depression_classification.py [--seed 42] [--smoke] [--leaky-control]
"""
import argparse, json, os, random, re, sys

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
HERE = os.path.dirname(os.path.abspath(__file__))

import emoji
import numpy as np
import pandas as pd
import torch
import nltk
import nlpaug.augmenter.word as naw
from sklearn.metrics import (accuracy_score, average_precision_score, classification_report,
                             confusion_matrix, f1_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.class_weight import compute_class_weight
from transformers import (BertForSequenceClassification, BertTokenizer, Trainer,
                          TrainingArguments, set_seed)

LABELS = ["minimum", "mild", "moderate", "severe"]
SPLIT_SEED = 42  # split and augmentation are fixed; --seed only changes training
N_AUG = {"mild": 5, "severe": 5, "moderate": 4}


def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+|#\w+", "", text)
    text = emoji.demojize(text).lower()
    return re.sub(r"\s+", " ", text).strip()


def make_splits():
    df = pd.read_csv(os.path.join(HERE, "data/Reddit_depression_dataset.csv"))
    df["text"] = df["text"].map(clean_text)
    df = df[df["text"] != ""].reset_index(drop=True)
    df["y"] = df["label"].map(LABELS.index)
    group = df.groupby("text").ngroup().values

    def cut(idx, k):
        sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=SPLIT_SEED)
        a, b = next(sgkf.split(idx, df["y"].values[idx], group[idx]))
        return idx[a], idx[b]

    rest, test = cut(np.arange(len(df)), 5)   # 20% test
    train, val = cut(rest, 8)                 # 10% validation
    train, val, test = (df.iloc[i][["text", "y"]].reset_index(drop=True) for i in (train, val, test))
    for a, b in ((train, val), (train, test), (val, test)):
        assert not set(a.text) & set(b.text)

    random.seed(SPLIT_SEED); np.random.seed(SPLIT_SEED)
    aug, rows = naw.SynonymAug(aug_src="wordnet"), []
    for text, y in zip(train.text, train.y):
        for _ in range(N_AUG.get(LABELS[y], 0)):
            out = aug.augment(text)
            rows.append((out[0] if out else text, y))
    train_aug = pd.concat([train, pd.DataFrame(rows, columns=["text", "y"])], ignore_index=True)
    return train, train_aug, val, test


def make_leaky_splits():
    """CONTROL ONLY: the original flawed order (augment everything, then split;
    best epoch chosen on the test set). Not for reporting as a result."""
    from sklearn.model_selection import train_test_split
    df = pd.read_csv(os.path.join(HERE, "data/Reddit_depression_dataset.csv"))
    df["text"] = df["text"].map(clean_text)
    df = df[df["text"] != ""].reset_index(drop=True)
    df["y"], df["src"] = df["label"].map(LABELS.index), np.arange(len(df))
    random.seed(SPLIT_SEED); np.random.seed(SPLIT_SEED)
    aug, rows = naw.SynonymAug(aug_src="wordnet"), []
    for text, y, s in zip(df.text, df.y, df.src):
        for _ in range(N_AUG.get(LABELS[y], 0)):
            out = aug.augment(text)
            rows.append((out[0] if out else text, y, s))
    full = pd.concat([df[["text", "y", "src"]], pd.DataFrame(rows, columns=["text", "y", "src"])], ignore_index=True)
    tr, te = train_test_split(full, test_size=0.2, stratify=full.y, random_state=42)
    leak = te.src.isin(set(tr.src))
    print("test posts with a sibling in train, by class:", leak.groupby(te.y).mean().round(3).tolist(), "overall", round(leak.mean(), 3))
    tr, te = tr.reset_index(drop=True), te.reset_index(drop=True)
    return tr, tr, te, te


class DS(torch.utils.data.Dataset):
    def __init__(self, tok, df):
        self.enc = tok(df.text.tolist(), max_length=128, padding="max_length", truncation=True, return_tensors="pt")
        self.y = torch.tensor(df.y.values)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return {**{k: v[i] for k, v in self.enc.items()}, "labels": self.y[i]}


class FocalTrainer(Trainer):
    alpha = None
    gamma = 1.5

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.model_accepts_loss_kwargs = False  # keep division by accumulation steps

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        out = model(**inputs)
        logp = torch.log_softmax(out.logits, -1).gather(1, labels[:, None]).squeeze(1)
        # Eq. (1): -alpha_t (1 - p_t)^gamma log(p_t)
        loss = (-self.alpha.to(logp)[labels] * (1 - logp.exp()) ** self.gamma * logp).mean()
        return (loss, out) if return_outputs else loss


def log_alerts(df, prob, path, threshold=0.90):
    """Log confident 'severe' predictions (first 100 characters) for human review."""
    severe = LABELS.index("severe")
    hits = np.where((prob.argmax(1) == severe) & (prob[:, severe] > threshold))[0]
    with open(path, "w") as f:
        for i in hits:
            f.write(f"confidence={prob[i, severe]:.4f}\t{df.text[i][:100]}\n")
    print("alerts for human review:", len(hits))


def metrics(y, prob):
    pred = prob.argmax(1)
    p = {}
    p["accuracy"] = accuracy_score(y, pred)
    p["macro_f1"] = f1_score(y, pred, average="macro")
    p["weighted_f1"] = f1_score(y, pred, average="weighted")
    p["roc_auc_ovr"] = roc_auc_score(y, prob, multi_class="ovr")
    p["pr_auc"] = {l: average_precision_score(y == i, prob[:, i]) for i, l in enumerate(LABELS)}
    p["report"] = classification_report(y, pred, target_names=LABELS, output_dict=True, zero_division=0)
    p["confusion"] = confusion_matrix(y, pred).tolist()
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--leaky-control", action="store_true")
    a = ap.parse_args()
    out = os.path.join(HERE, "smoke" if a.smoke else ("leaky_control" if a.leaky_control else f"seed{a.seed}"))
    os.makedirs(out, exist_ok=True)

    for pkg in ("wordnet", "omw-1.4", "averaged_perceptron_tagger_eng"):
        nltk.download(pkg, quiet=True)
    train, train_aug, val, test = make_leaky_splits() if a.leaky_control else make_splits()
    counts = {n: d.y.value_counts().sort_index().tolist() for n, d in
              dict(train=train, train_aug=train_aug, val=val, test=test).items()}
    print("counts", LABELS, counts, flush=True)
    test.to_csv(os.path.join(out, "test.csv"), index=False)
    weights = compute_class_weight("balanced", classes=np.arange(4), y=train_aug.y)
    if a.smoke:
        train_aug, val, test = train_aug.sample(64, random_state=0), val.head(80), test

    set_seed(a.seed)
    tok = BertTokenizer.from_pretrained("bert-base-uncased")
    model = BertForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=4)
    args = TrainingArguments(
        output_dir=os.path.join(out, "ckpt"), seed=a.seed, num_train_epochs=1 if a.smoke else 7,
        per_device_train_batch_size=4, gradient_accumulation_steps=4, per_device_eval_batch_size=64,
        learning_rate=1e-5, warmup_steps=500, weight_decay=0.01,
        eval_strategy="epoch", save_strategy="epoch", save_total_limit=1,
        load_best_model_at_end=True, metric_for_best_model="macro_f1",
        logging_steps=100, report_to="none", dataloader_num_workers=2, disable_tqdm=True)
    FocalTrainer.alpha = torch.tensor(weights, dtype=torch.float)
    tr = FocalTrainer(model=model, args=args, train_dataset=DS(tok, train_aug), eval_dataset=DS(tok, val),
                      compute_metrics=lambda e: {"macro_f1": f1_score(e.label_ids, e.predictions.argmax(1), average="macro"),
                                                 "accuracy": accuracy_score(e.label_ids, e.predictions.argmax(1))})
    tr.train()

    prob = torch.softmax(torch.tensor(tr.predict(DS(tok, test)).predictions), -1).numpy()
    m = metrics(test.y.values, prob)
    m.update(seed=a.seed, counts=counts, class_weights=weights.tolist(), best_ckpt=tr.state.best_model_checkpoint,
             best_val_macro_f1=tr.state.best_metric,
             val_history=[{k: h[k] for k in ("epoch", "eval_macro_f1", "eval_accuracy")} for h in tr.state.log_history if "eval_macro_f1" in h])
    np.save(os.path.join(out, "test_probs.npy"), prob)
    log_alerts(test, prob, os.path.join(out, "alerts.log"))
    json.dump(m, open(os.path.join(out, "metrics.json"), "w"), indent=1)
    tr.save_model(os.path.join(out, "model")); tok.save_pretrained(os.path.join(out, "model"))
    print(classification_report(test.y, prob.argmax(1), target_names=LABELS, digits=3, zero_division=0))
    print({k: m[k] for k in ("accuracy", "macro_f1", "weighted_f1", "roc_auc_ovr", "pr_auc", "best_val_macro_f1")}, m["confusion"])


if __name__ == "__main__":
    main()
