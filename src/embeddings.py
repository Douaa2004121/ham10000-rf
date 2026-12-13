"""Embeddings pré-entraînés : ResNet50 (supervisé ImageNet) et DINO ViT-S/16 (auto-supervisé)."""
import numpy as np, torch, torchvision
from torchvision import transforms as T
from tqdm import tqdm
from config import *
from data import load_df, load_rgb

dev = "cuda" if torch.cuda.is_available() else "cpu"
tf = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])


def get_model(name):
    if name == "resnet50":
        m = torchvision.models.resnet50(weights="IMAGENET1K_V2"); m.fc = torch.nn.Identity()
    elif name == "dino_vits16":
        m = torch.hub.load("facebookresearch/dino:main", "dino_vits16")
    else:
        raise ValueError(name)
    return m.eval().to(dev)


class PathDS(torch.utils.data.Dataset):
    def __init__(self, items): self.items = items            # chemins ou images PIL
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        it = self.items[i]
        return tf(load_rgb(it) if isinstance(it, str) else it.convert("RGB"))


@torch.no_grad()
def embed(model, items, bs=64, workers=2):
    out = []
    for x in tqdm(torch.utils.data.DataLoader(PathDS(items), batch_size=bs, num_workers=workers)):
        out.append(model(x.to(dev)).cpu().numpy())
    return np.concatenate(out)


if __name__ == "__main__":
    for name in ("resnet50", "dino_vits16"):
        model = get_model(name)
        for split in ("train", "val", "test"):
            X = embed(model, list(load_df(split).path), workers=4)
            np.save(FEAT / f"{name}_{split}.npy", X); print(name, split, X.shape)
