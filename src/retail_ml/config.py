from pathlib import Path
import os
from dotenv import load_dotenv

load_dotenv()
ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT_DIR / "data"))
MODEL_DIR = Path(os.getenv("MODEL_DIR", ROOT_DIR / "models"))
REPORT_DIR = ROOT_DIR / "reports"
RANDOM_SEED = int(os.getenv("RANDOM_SEED", "42"))
MODEL_VERSION = "1.0.0"
for directory in (DATA_DIR, MODEL_DIR, REPORT_DIR):
    directory.mkdir(parents=True, exist_ok=True)
