"""CBIR : requêtes = test, galerie = train ; Precision@k, mAP et P@5 macro-moyenné par classe (distance cosinus)."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from config import *
from data import load_df, load_rgb, labels

l2 = lambda x: x / np.linalg.norm(x, axis=1, keepdims=True)
ytr, yte = labels("train"), labels("test")
dtr, dte = load_df("train"), load_df("test")
rows = []
for name in ("classic", "resnet50", "dino_vits16", "ae"):
    G, Q = np.load(FEAT / f"{name}_train.npy"), np.load(FEAT / f"{name}_test.npy")
    mu, sd = G.mean(0), G.std(0) + 1e-8; G, Q = (G - mu) / sd, (Q - mu) / sd   # standardisation avant cosinus
    order = np.argsort(-(l2(Q) @ l2(G).T), axis=1)
    rel = ytr[order] == yte[:, None]
    ap = np.array([(np.cumsum(r) / np.arange(1, len(r) + 1))[r].mean() for r in rel])
    p5 = rel[:, :5].mean(1)
    rows.append(dict(features=name, P_at_1=rel[:, 0].mean(), P_at_5=p5.mean(), P_at_10=rel[:, :10].mean(),
                     mAP=ap.mean(), P_at_5_macro=np.mean([p5[yte == c].mean() for c in range(len(CLASSES))]),
                     mAP_macro=np.mean([ap[yte == c].mean() for c in range(len(CLASSES))])))
    print(rows[-1])
    if name == "dino_vits16":   # figure de démo : une requête par classe + top-5
        fig, ax = plt.subplots(len(CLASSES), 6, figsize=(12, 14))
        for i, c in enumerate(range(len(CLASSES))):
            q = int(np.where(yte == c)[0][0])
            ax[i, 0].imshow(load_rgb(dte.path[q])); ax[i, 0].set_title("requête\n" + dte.label[q], fontsize=8)
            for j in range(5):
                k = order[q, j]; ax[i, j + 1].imshow(load_rgb(dtr.path[k]))
                ax[i, j + 1].set_title(dtr.label[k], fontsize=8, color="green" if ytr[k] == yte[q] else "red")
        [a.axis("off") for a in ax.ravel()]; plt.tight_layout(); plt.savefig(FIGS / "cbir_demo.png", dpi=120)
pd.DataFrame(rows).to_csv(OUT / "cbir.csv", index=False)
