"""Where the dashboard reads its inputs. Accessed as `paths.RESULTS` so tests can point it elsewhere."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
CONFIG = ROOT / "config"
