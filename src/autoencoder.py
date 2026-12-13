"""Autoencodeur convolutif (RGB 128x128) entraîné sur le TRAIN uniquement ; le latent sert de représentation."""
import numpy as np, torch, torch.nn as nn
from tqdm import tqdm
from config import *
from data import load_df, load_rgb

dev = "cuda" if torch.cuda.is_available() else "cpu"
S, Z = 128, 128


def to_uint8(df):
    arr = np.stack([np.array(load_rgb(p).resize((S, S))) for p in tqdm(df.path)])
    return torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()   # (N,3,S,S) uint8


class AE(nn.Module):
    def __init__(self, z=Z):
        super().__init__()
        c = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, 2, 1), nn.BatchNorm2d(o), nn.ReLU())
        d = lambda i, o: nn.Sequential(nn.ConvTranspose2d(i, o, 4, 2, 1), nn.BatchNorm2d(o), nn.ReLU())
        self.enc = nn.Sequential(c(3, 32), c(32, 64), c(64, 128), c(128, 128), nn.Flatten(), nn.Linear(128 * 8 * 8, z))
        self.fc = nn.Linear(z, 128 * 8 * 8)
        self.dec = nn.Sequential(d(128, 128), d(128, 64), d(64, 32), nn.ConvTranspose2d(32, 3, 4, 2, 1), nn.Sigmoid())

    def forward(self, x):
        z = self.enc(x)
        return self.dec(self.fc(z).view(-1, 128, 8, 8)), z


def batches(X, bs, shuffle=False):
    idx = torch.randperm(len(X)) if shuffle else torch.arange(len(X))
    for i in range(0, len(X), bs):
        yield X[idx[i:i + bs]].float().div(255).to(dev)


if __name__ == "__main__":
    torch.manual_seed(SEED)
    X = {s: to_uint8(load_df(s)) for s in ("train", "val", "test")}
    model = AE().to(dev); opt = torch.optim.Adam(model.parameters(), 1e-3)
    for ep in range(40):
        model.train(); tot = 0
        for x in batches(X["train"], 64, True):
            r, _ = model(x); loss = nn.functional.mse_loss(r, x)
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(x)
        if ep % 5 == 0 or ep == 39:
            model.eval()
            with torch.no_grad():
                vl = np.mean([nn.functional.mse_loss(model(x)[0], x).item() for x in batches(X["val"], 128)])
            print(f"epoch {ep:02d}  train MSE {tot/len(X['train']):.5f}  val MSE {vl:.5f}")
    model.eval()
    with torch.no_grad():
        for s in X:
            np.save(FEAT / f"ae_{s}.npy", np.concatenate([model(x)[1].cpu().numpy() for x in batches(X[s], 128)]))
    torch.save(model.state_dict(), MODELS / "ae.pt")
