"""Courbe macro-F1 (validation) en fonction du nombre d'images étiquetées par classe (classes rares plafonnées)."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from config import *
from data import labels

NS, SEEDS = [1, 2, 5, 10, 25, 50, 80], range(5)
ytr, yva = labels("train"), labels("val")
rows = []
for name in ("classic", "resnet50", "dino_vits16", "ae"):
    Xtr, Xva = np.load(FEAT / f"{name}_train.npy"), np.load(FEAT / f"{name}_val.npy")
    for n in NS:
        for s in SEEDS:
            rng = np.random.default_rng(s)
            idx = np.concatenate([rng.choice(np.where(ytr == c)[0], min(n, (ytr == c).sum()), replace=False) for c in range(len(CLASSES))])
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced")).fit(Xtr[idx], ytr[idx])
            p = clf.predict(Xva)
            rows.append(dict(features=name, n_per_class=n, seed=s, macro_f1=f1_score(yva, p, average="macro"),
                             bal_acc=balanced_accuracy_score(yva, p)))
df = pd.DataFrame(rows); df.to_csv(OUT / "label_efficiency.csv", index=False)
g = df.groupby(["features", "n_per_class"]).macro_f1.agg(["mean", "std"]).reset_index()
for name, d in g.groupby("features"):
    plt.errorbar(d.n_per_class, d["mean"], d["std"], marker="o", capsize=3, label=name)
plt.xscale("log"); plt.xlabel("images étiquetées par classe"); plt.ylabel("macro-F1 (val)"); plt.legend(); plt.grid(alpha=.3)
plt.savefig(FIGS / "label_efficiency.png", dpi=150, bbox_inches="tight")
print(g.pivot(index="n_per_class", columns="features", values="mean").round(3))
