import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score, roc_auc_score
from config import *


def compute(y, pred, proba=None):
    r = dict(acc=accuracy_score(y, pred), bal_acc=balanced_accuracy_score(y, pred),
             macro_f1=f1_score(y, pred, average="macro"),
             mel_recall=recall_score(y, pred, labels=[MEL], average=None)[0])
    if proba is not None:
        r["auc_ovr"] = roc_auc_score(y, proba, multi_class="ovr", average="macro", labels=list(range(len(CLASSES))))
    return r


def boot_ci(y, pred, n=1000):
    """IC 95 % bootstrap du macro-F1 (important : les classes rares ont très peu d'images de test)."""
    rng = np.random.default_rng(SEED)
    f = [f1_score(y[i], pred[i], average="macro") for i in (rng.integers(0, len(y), len(y)) for _ in range(n))]
    return tuple(np.percentile(f, [2.5, 97.5]))
