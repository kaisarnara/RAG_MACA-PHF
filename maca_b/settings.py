from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKS_DIR = ROOT / "knowledge_packs"
INDEX_DIR = ROOT / "data" / "indexes"
DEFAULT_PACK = "storytelling_with_data"
GOLD_DIR = ROOT / "datasets" / "gold"
POOL_DIR = ROOT / "data" / "pools"
RESULTS_DIR = ROOT / "data" / "results"