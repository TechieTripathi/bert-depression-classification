"""Figures 2 and 3 and the summary numbers for the corrected paper. Usage: python figures.py <out_dir>"""
import json, os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)); out = sys.argv[1]; os.makedirs(out, exist_ok=True)
L = ["minimum", "mild", "moderate", "severe"]
plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "font.family": "DejaVu Sans", "axes.linewidth": .6})
M = {s: json.load(open(f"{H}/{s}/metrics.json")) for s in ("seed42", "seed1", "seed2", "leaky_control")}
cm = np.array(M["seed42"]["confusion"]); frac = cm / cm.sum(1, keepdims=True)
fig, ax = plt.subplots(figsize=(3.4, 2.8))
im = ax.imshow(frac, cmap="Greys", vmin=0, vmax=1)
for i in range(4):
    for j in range(4):
        ax.text(j, i, f"{cm[i, j]}\n({frac[i, j]:.0%})", ha="center", va="center", color="w" if frac[i, j] > .5 else "k", fontsize=8)
ax.set_xticks(range(4), L); ax.set_yticks(range(4), L); ax.set_xlabel("Predicted"); ax.set_ylabel("True")
fig.colorbar(im, label="Share of true class", fraction=.046).ax.tick_params(labelsize=7)
fig.tight_layout(pad=.3); fig.savefig(f"{out}/fig2.pdf"); plt.close()

d = pd.read_csv(f"{H}/seed42/shap_words.csv", keep_default_na=False); d["ms"] = d.moderate + d.severe
g = d.groupby("word").agg(posts=("post", "nunique"), n=("ms", "size"), mean=("ms", "mean"), mabs=("ms", lambda x: x.abs().mean()))
f = g[g.posts >= 10].sort_values("mabs", ascending=False); f["rank"] = range(1, len(f) + 1)
top, clin = list(f.index[:10]), ["ptsd", "trauma", "therapy"]
rng = np.random.default_rng(0); fig, ax = plt.subplots(figsize=(4.7, 3.3)); ys = list(range(10)) + [11, 12, 13]
for w, y in zip(top + clin, ys):
    v = d.ms[d.word == w].values
    ax.scatter(v, y + rng.uniform(-.22, .22, len(v)), s=5, c="0.25" if y < 10 else "tab:red", marker="o" if y < 10 else "^", alpha=.6, lw=0)
    ax.plot([v.mean()] * 2, [y - .36, y + .36], c="k", lw=1.2)
ax.axvline(0, c="0.5", lw=.6); ax.axhline(10, c="0.6", lw=.6, ls=":")
ax.set_yticks(ys, [f"{w} ({g.posts[w]})" for w in top + clin]); ax.invert_yaxis()
ax.set_xlabel("SHAP value (change in probability of moderate or severe)")
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout(pad=.3); fig.savefig(f"{out}/fig3.pdf"); plt.close()
if __name__ == "__main__":
    for s, m in M.items():
        print(s, {k: round(m[k], 4) for k in ("accuracy", "macro_f1", "weighted_f1", "roc_auc_ovr")}, {k: round(v, 3) for k, v in m["pr_auc"].items()})
        print("  ", {k: [round(m["report"][k][q], 3) for q in ("precision", "recall", "f1-score")] for k in L})
    for k in ("accuracy", "macro_f1", "roc_auc_ovr"):
        v = [M[s][k] for s in ("seed42", "seed1", "seed2")]; print(k, "mean %.3f sd %.3f" % (np.mean(v), np.std(v, ddof=1)))
    print({l: "%.3f±%.3f" % (np.mean(v := [M[s]["report"][l]["f1-score"] for s in ("seed42", "seed1", "seed2")]), np.std(v, ddof=1)) for l in L})
    print("words >=10 posts:", len(f)); print(f.loc[top + clin].round(4)); print("overall mean abs", d.ms.abs().mean())
    print("top positive mean\n", f.sort_values("mean", ascending=False).head(12).round(4)); print("max |SHAP|", d.ms.abs().max(), "best ckpt", M["seed42"]["val_history"])
    q = np.load(f"{H}/seed42/test_probs.npy"); print("max severe prob", q[:, 3].max(), "pred severe", (q.argmax(1) == 3).sum(), "max prob<.3:", (q.max(1) < .3).sum())
