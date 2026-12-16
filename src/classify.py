"""Classification sur features : linear probing, SVM, RF (OOB), XGBoost, stacking (OOF groupé par lésion).

python classify.py classic resnet50 dino_vits16 ae           -> validation + CV 5 plis groupée (train+val)
python classify.py resnet50 --sanity                           -> test de sanité : labels mélangés => bal_acc ≈ 1/7
python classify.py resnet50 --test                             -> évaluation FINALE sur test (une seule fois par features)
"""
import sys, joblib, numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier
from config import *
from data import load_df, labels
from metrics import compute, boot_ci


class XGBBalanced(XGBClassifier):
    """XGBoost avec poids d'échantillons équilibrés (gestion du déséquilibre de classes)."""
    def fit(self, X, y, **kw):
        return super().fit(X, y, sample_weight=compute_sample_weight("balanced", y), **kw)


def prep(dim):  # standardisation (+ PCA 128 si dimension élevée, pour accélérer SVM/RF/XGB)
    return [StandardScaler()] + ([PCA(n_components=128, random_state=SEED)] if dim > 128 else [])


def base_models(dim):
    return {
        "svm": make_pipeline(*prep(dim), SVC(C=10, probability=True, class_weight="balanced", random_state=SEED)),
        "rf": make_pipeline(*prep(dim), RandomForestClassifier(n_estimators=500, oob_score=True, class_weight="balanced",
                                                               n_jobs=-1, random_state=SEED)),
        "xgb": make_pipeline(*prep(dim), XGBBalanced(n_estimators=200, max_depth=4, learning_rate=0.1, subsample=0.8,
                                                      colsample_bytree=0.5, n_jobs=-1, random_state=SEED)),
    }


class GroupStacking:
    """Stacking avec prédictions out-of-fold groupées par lesion_id (pas de fuite entre images d'une même lésion)."""
    def __init__(self, dim): self.dim = dim

    def fit(self, X, y, groups):
        self.bases = base_models(self.dim)
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
        oof = np.hstack([cross_val_predict(clone(m), X, y, cv=cv, groups=groups, method="predict_proba")
                         for m in self.bases.values()])
        self.meta = LogisticRegression(max_iter=2000, class_weight="balanced").fit(oof, y)
        for m in self.bases.values():
            m.fit(X, y)
        return self

    def _f(self, X): return np.hstack([m.predict_proba(X) for m in self.bases.values()])
    def predict_proba(self, X): return self.meta.predict_proba(self._f(X))
    def predict(self, X): return self.meta.predict(self._f(X))


def make_models(dim):
    b = base_models(dim)
    return {"linear_probe": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced")),
            "svm_rbf": b["svm"], "rf_bagging": b["rf"], "xgboost": b["xgb"], "stacking": GroupStacking(dim)}


def fit(m, X, y, g):
    return m.fit(X, y, g) if isinstance(m, GroupStacking) else m.fit(X, y)


def run(name, mode):
    X = {s: np.load(FEAT / f"{name}_{s}.npy") for s in ("train", "val", "test")}
    d = {s: load_df(s) for s in X}
    y = {s: labels(s) for s in X}
    dim = X["train"].shape[1]
    Xf, yf = np.vstack([X["train"], X["val"]]), np.concatenate([y["train"], y["val"]])
    gf = np.concatenate([d["train"].lesion_id, d["val"].lesion_id])
    rows = []

    if mode == "sanity":
        m = make_models(dim)["linear_probe"].fit(X["train"], np.random.default_rng(SEED).permutation(y["train"]))
        r = compute(y["val"], m.predict(X["val"]))
        print(f"[{name}] labels mélangés -> bal_acc={r['bal_acc']:.3f} (attendu ≈ {1/len(CLASSES):.3f})")
        return

    if mode == "test":  # fit sur train+val, évaluation unique sur test
        preds = pd.DataFrame({"image_id": d["test"].image_id, "y_true": y["test"]})
        for mname, m in make_models(dim).items():
            fit(m, Xf, yf, gf); p, pr = m.predict(X["test"]), m.predict_proba(X["test"])
            lo, hi = boot_ci(y["test"], p)
            rows.append(dict(features=name, model=mname, **compute(y["test"], p, pr), f1_ci_low=lo, f1_ci_high=hi))
            print(rows[-1])
            preds[mname] = p
            pd.DataFrame(classification_report(y["test"], p, target_names=CLASSES, output_dict=True, zero_division=0)).T\
                .to_csv(OUT / f"report_{name}_{mname}.csv")
            pd.DataFrame(confusion_matrix(y["test"], p, labels=range(len(CLASSES))), index=CLASSES, columns=CLASSES)\
                .to_csv(OUT / f"cm_{name}_{mname}.csv")
            if mname == "linear_probe":
                joblib.dump(m, MODELS / f"{name}_linear_probe.joblib")
        preds.to_csv(OUT / f"preds_{name}.csv", index=False)
        pd.DataFrame(rows).to_csv(OUT / f"test_{name}.csv", index=False)
        return

    # --- mode validation : fit sur train, éval sur val ; CV 5 plis groupée sur train+val (sauf stacking, trop long) ---
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
    for mname, m in make_models(dim).items():
        fit(m, X["train"], y["train"], d["train"].lesion_id.values)
        r = compute(y["val"], m.predict(X["val"]), m.predict_proba(X["val"]))
        if mname == "rf_bagging":
            r["oob_acc"] = m[-1].oob_score_   # optimiste : l'OOB n'est pas groupé par lésion
        if mname != "stacking":
            s = cross_val_score(make_models(dim)[mname], Xf, yf, cv=cv, groups=gf, scoring="f1_macro")
            r.update(cv_f1_mean=s.mean(), cv_f1_std=s.std())
        rows.append(dict(features=name, model=mname, **r)); print(rows[-1])
    pd.DataFrame(rows).to_csv(OUT / f"val_{name}.csv", index=False)


if __name__ == "__main__":
    names = [a for a in sys.argv[1:] if not a.startswith("--")]
    mode = "test" if "--test" in sys.argv else "sanity" if "--sanity" in sys.argv else "val"
    for n in names:
        run(n, mode)
