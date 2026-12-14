from pathlib import Path

SEED = 42
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "HAM10000"      # dossier contenant HAM10000_metadata.csv et les images (structure libre)
OUT = ROOT / "outputs"
FEAT = OUT / "features"
MODELS = OUT / "models"
FIGS = OUT / "figures"
for p in (OUT, FEAT, MODELS, FIGS):
    p.mkdir(parents=True, exist_ok=True)

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
CLASS_NAMES = {"akiec": "kératose actinique / Bowen", "bcc": "carcinome basocellulaire", "bkl": "kératose bénigne",
               "df": "dermatofibrome", "mel": "mélanome", "nv": "nævus mélanocytaire", "vasc": "lésion vasculaire"}
MEL = CLASSES.index("mel")
SPLIT_CSV = OUT / "splits.csv"
