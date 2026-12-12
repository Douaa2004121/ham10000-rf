"""Split UNIQUE train/val/test (~70/15/15), stratifié par classe ET groupé par lesion_id (pas de fuite entre images d'une même lésion)."""
import numpy as np, pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from config import *

N_FOLDS = 20  # chaque pli ≈ 5 % : plis 0-13 -> train, 14-16 -> val, 17-19 -> test


def build_splits():
    meta_path = next(DATA_DIR.rglob("HAM10000_metadata.csv"))
    meta = pd.read_csv(meta_path)
    imgs = {p.stem: p for p in DATA_DIR.rglob("*.jpg")}
    meta["path"] = meta.image_id.map(lambda i: str(imgs[i]) if i in imgs else None)
    missing = int(meta.path.isna().sum())
    print(f"{len(meta)} lignes de métadonnées, {missing} images introuvables")
    meta = meta.dropna(subset=["path"]).reset_index(drop=True)
    meta["label"] = meta.dx
    assert set(meta.label) == set(CLASSES), set(meta.label)

    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    fold = np.zeros(len(meta), int)
    for k, (_, idx) in enumerate(sgkf.split(meta, meta.label, groups=meta.lesion_id)):
        fold[idx] = k
    meta["split"] = np.where(fold < 14, "train", np.where(fold < 17, "val", "test"))

    # --- contrôles anti-fuite ---
    n_leak = int((meta.groupby("lesion_id").split.nunique() > 1).sum())
    assert n_leak == 0, f"{n_leak} lésions présentes dans plusieurs splits"
    print("lésions partagées entre splits : 0 (OK)")
    print(meta.groupby(["split", "label"]).size().unstack())
    print((meta.groupby("split").size() / len(meta)).round(3).to_dict())
    meta.to_csv(SPLIT_CSV, index=False)
    return meta


def load_df(split=None):
    df = pd.read_csv(SPLIT_CSV)
    return df if split is None else df[df.split == split].reset_index(drop=True)


def load_rgb(path):
    return Image.open(path).convert("RGB")


def labels(split):
    return load_df(split).label.map(CLASSES.index).values


if __name__ == "__main__":
    build_splits()
