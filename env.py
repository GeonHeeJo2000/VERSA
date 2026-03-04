import os
from pathlib import Path

PROJECT_DIR = Path(__file__).parents[0] # versa
DATA_DIR = Path(os.getenv("DATA_DIR", PROJECT_DIR / "data")) # versa/data

BEPRO_DATA_DIR = Path(DATA_DIR / "raw" / "bepro") # versa/data/bepro
STATSBOMB_DATA_DIR = Path(DATA_DIR / "raw" / "statsbomb") # versa/data/statsbomb
WYSCOUNT_DATA_DIR = Path(DATA_DIR / "raw" / "wyscout") # versa/data/wyscout

