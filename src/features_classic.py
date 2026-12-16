"""Baseline : descripteurs classiques (couleur RGB/HSV, HOG, LBP, GLCM) sur images 128x128."""
import numpy as np
from tqdm import tqdm
from skimage.feature import hog, local_binary_pattern, graycomatrix, graycoprops
from skimage.color import rgb2hsv
from config import *
from data import load_df, load_rgb

S = 128


def describe(pil):
    im = np.array(pil.convert("RGB").resize((S, S)))
    gray = np.array(pil.convert("L").resize((S, S)))
    color = np.concatenate([im.reshape(-1, 3).mean(0), im.reshape(-1, 3).std(0)])
    hsv = rgb2hsv(im)
    hsv_h = np.concatenate([np.histogram(hsv[..., c], bins=8, range=(0, 1), density=True)[0] for c in range(3)])
    h = hog(gray, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2))
    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
    lh = np.histogram(lbp, bins=10, range=(0, 10), density=True)[0]
    q = (gray // 8).astype(np.uint8)  # 32 niveaux
    glcm = graycomatrix(q, distances=[1, 3], angles=[0, np.pi / 2], levels=32, symmetric=True, normed=True)
    g = np.concatenate([graycoprops(glcm, p).ravel() for p in ("contrast", "homogeneity", "energy", "correlation")])
    return np.concatenate([color, hsv_h, h, lh, g])


def describe_many(pil_images):
    return np.stack([describe(im) for im in pil_images])


if __name__ == "__main__":
    for split in ("train", "val", "test"):
        df = load_df(split)
        X = describe_many([load_rgb(p) for p in tqdm(df.path, desc=split)])
        np.save(FEAT / f"classic_{split}.npy", X)
        print(split, X.shape)
