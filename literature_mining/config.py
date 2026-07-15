"""
Project structure:

LLM_RAG/
├── data/
│   └── literature_mining/
├── literature_mining/
│   ├── __init__.py
│   ├── .env
│   ├── api_openalex.py
│   ├── config.py
│   ├── doi_discovery.py
│   └── utils.py
├── .gitignore
└── requirements.txt
"""

import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set

from dotenv import load_dotenv

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent
DATA_DIR = PROJECT_ROOT / "data" / "literature_mining"
ENV_PATH = PACKAGE_DIR / ".env"

load_dotenv(ENV_PATH)

OPENALEX_API_KEY: str | None = os.getenv("OPENALEX_API_KEY")

YEAR_START = 2000
YEAR_END = 2026
PER_PAGE = 50
REQUEST_TIMEOUT = 30
REQUEST_DELAY = 1.0
HAS_ABSTRACT = True
USER_AGENT = "Practice_RAG v0.1"

SEARCH_QUERIES_GENERAL: List[str] = [
    # Level 1: direct ESIPT terminology
    '"excited-state intramolecular proton transfer"',
    '"excited state intramolecular proton transfer"',
    'ESIPT AND fluorescence',
    'ESIPT AND photophysics',
    'ESIPT AND fluorophore',

    # Level 2: ESIPT mechanism and photophysical signatures
    'ESIPT AND "proton transfer mechanism"',
    'ESIPT AND "intramolecular hydrogen bond"',
    'ESIPT AND "keto-enol tautomerization"',
    'ESIPT AND "enol-keto tautomerization"',
    'ESIPT AND "dual emission"',
    'ESIPT AND "large Stokes shift"',
    'ESIPT AND "excited-state dynamics"',
    'ESIPT AND "ultrafast proton transfer"',
]

SEARCH_QUERIES_SPECIFIC: List[str] = [
    # Level 1: optical properties required for literature mining
    'ESIPT AND "emission wavelength"',
    'ESIPT AND "absorption wavelength"',
    'ESIPT AND "photoluminescence quantum yield"',
    'ESIPT AND "fluorescence quantum yield"',
    'ESIPT AND "fluorescence lifetime"',
    'ESIPT AND "radiative decay rate"',
    'ESIPT AND "nonradiative decay rate"',

    # Level 2: solid-state and aggregation-related emission
    'ESIPT AND "solid-state emission"',
    'ESIPT AND "solid state fluorescence"',
    'ESIPT AND "aggregation-induced emission"',
    'ESIPT AND AIE',
    'ESIPT AND "aggregation-induced emission enhancement"',
    'ESIPT AND AIEE',

    # Level 3: optoelectronic and OLED applications
    'ESIPT AND OLED',
    'ESIPT AND "organic light-emitting diode"',
    'ESIPT AND electroluminescence',
    'ESIPT AND "external quantum efficiency"',
    'ESIPT AND "device efficiency"',
    'ESIPT AND "white-light emission"',
    'ESIPT AND "near-infrared emission"',
    'ESIPT AND TADF',
    'ESIPT AND "thermally activated delayed fluorescence"',

    # Level 4: common ESIPT molecular scaffolds
    '"hydroxyphenyl benzothiazole" AND ESIPT',
    '"hydroxyphenyl benzoxazole" AND ESIPT',
    '"hydroxyphenyl benzimidazole" AND ESIPT',
    '"3-hydroxyflavone" AND ESIPT',
    'salicylideneaniline AND ESIPT',
    '"Schiff base" AND ESIPT',
    'hydrazone AND ESIPT',
    '"imidazole-phenol" AND ESIPT',

    # Level 5: advanced ESIPT emitter concepts
    '"multiple ESIPT" AND fluorescence',
    '"dual ESIPT" AND fluorescence',
    '"single-molecule white-light emission" AND ESIPT',
    '"amplified spontaneous emission" AND ESIPT',
    '"circularly polarized luminescence" AND ESIPT',
]

PAPERS_PATH = DATA_DIR / "openalex_records.json"
WHITELIST_JOURNALS_PATH = DATA_DIR / "whitelist_journals.csv"