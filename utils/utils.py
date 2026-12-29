import math
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def load_dataset(path) -> pd.DataFrame:
	path = Path(path)
	if not path.exists():
		raise FileNotFoundError(f"Fichier introuvable : {path}")
	return pd.read_csv(path)


def load_labels(path):
	with open(path) as f:
		return [line.strip() for line in f if line.strip()]
