import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set

from dotenv import load_dotenv

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent
DATA_DIR = PROJECT_ROOT / "data"
ENV_PATH = PACKAGE_DIR / ".env"
MIN_TEXT_CHARACTERS = 1000

FULL_RECORDS_PATH = DATA_DIR / "literature_mining" / "full_records.json"
RAG_READY_RECORDS_PATH = DATA_DIR / "rag" / "rag_ready_records.json"