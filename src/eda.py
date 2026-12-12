"""Analyse exploratoire : déséquilibre, âge/sexe/localisation, exemples par classe (figures pour le rapport)."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from config import *
from data import load_df, load_rgb

df = load_df()
print(df.groupby("split").label.value_counts().unstack().to_string())
print(f"{df.lesion_id.nunique()} lésions pour {len(df)} images ; {(df.groupby('lesion_id').size() > 1).sum()} lésions avec plusieurs images")

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
order = df.label.value_counts().index
sns.countplot(data=df, x="label", order=order, hue="split", ax=ax[0]); ax[0].set_title("Distribution des classes par split")
sns.boxplot(data=df, x="label", y="age", order=order, ax=ax[1]); ax[1].set_title("Âge par classe")
sns.countplot(data=df, y="localization", ax=ax[2]); ax[2].set_title("Localisation")
plt.tight_layout(); plt.savefig(FIGS / "eda_distributions.png", dpi=150)

fig, ax = plt.subplots(len(CLASSES), 6, figsize=(12, 14))
for i, c in enumerate(CLASSES):
    sample = df[(df.label == c) & (df.split == "train")].sample(6, random_state=SEED)
    for j, p in enumerate(sample.path):
        ax[i, j].imshow(load_rgb(p)); ax[i, j].axis("off")
    ax[i, 0].set_title(c, fontsize=9, loc="left")
plt.tight_layout(); plt.savefig(FIGS / "eda_exemples.png", dpi=120)
