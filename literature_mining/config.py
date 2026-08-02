from __future__ import annotations

import os
from typing import List

from project_config import LITERATURE_DATA_DIR


# ========== API KEYS ==========

OPENALEX_API_KEY=os.getenv("OPENALEX_API_KEY")
ELSEVIER_API_KEY=os.getenv("ELSEVIER_API_KEY")
WILEY_TDM_TOKEN=os.getenv("WILEY_TDM_TOKEN")


# ========== OPENALEX SETTINGS ==========

YEAR_START=2000
YEAR_END=2026
PER_PAGE=50
MAX_OPENALEX_PER_PAGE=100
MAX_WORKS_PER_QUERY=300
REQUEST_TIMEOUT=30
REQUEST_DELAY=1.0
HAS_ABSTRACT=True
USER_AGENT="Practice_RAG v0.1"
OPENALEX_MAILTO="csdinh@connect.ust.hk"


# ========== DOWNLOAD SETTINGS ==========

DOWNLOAD_REQUEST_INTERVAL=3.0
DOWNLOAD_TIMEOUT=180.0
WILEY_REQUEST_INTERVAL=10.5
WILEY_MAX_RETRIES=3
WILEY_RATE_LIMIT_COOLDOWN=600.0
ASSET_VERSION=2


# ========== DATA PATHS ==========

RAW_DATA_DIR=LITERATURE_DATA_DIR/"raw"
ASSET_DATA_DIR=RAW_DATA_DIR/"assets"
PAPERS_PATH=LITERATURE_DATA_DIR/"openalex_records.json"
CLASSIFIED_PAPERS_PATH=LITERATURE_DATA_DIR/"classified_records.json"
FULL_RECORDS_PATH=LITERATURE_DATA_DIR/"full_records.json"
WHITELIST_JOURNALS_PATH=LITERATURE_DATA_DIR/"whitelist_journals.csv"

for path in (LITERATURE_DATA_DIR,RAW_DATA_DIR,ASSET_DATA_DIR):
    path.mkdir(parents=True,exist_ok=True)


# ========== GENERAL SEARCH QUERIES ==========

SEARCH_QUERIES_GENERAL: List[str] = [
    # Level 1: direct ESIPT terminology
    '"excited-state intramolecular proton transfer"',
    '"excited state intramolecular proton transfer"',
    '"excited-state intramolecular proton-transfer"',
    '"excited state intramolecular proton-transfer"',
    'ESIPT',

    # Level 2: alternative descriptions of the ESIPT process
    '"photoinduced intramolecular proton transfer"',
    '"photo-induced intramolecular proton transfer"',
    '"intramolecular excited-state proton transfer"',
    '"intramolecular proton transfer in the excited state"',
    '"excited-state proton tautomerization"',
    '"excited-state phototautomerization"',

    # Level 3: ESIPT mechanism and tautomeric forms
    'ESIPT AND tautomerization',
    'ESIPT AND phototautomerization',
    'ESIPT AND "enol-keto tautomerization"',
    'ESIPT AND "enol-to-keto tautomerization"',
    'ESIPT AND "keto-enol tautomerization"',
    'ESIPT AND "proton-transferred tautomer"',
    'ESIPT AND "normal tautomer"',
    'ESIPT AND "intramolecular hydrogen bond"',
    'ESIPT AND "excited-state hydrogen bond"',
    'ESIPT AND "proton donor" AND "proton acceptor"',
    'ESIPT AND "four-level photocycle"',

    # Level 4: characteristic ESIPT photophysics
    'ESIPT AND fluorescence',
    'ESIPT AND photoluminescence',
    'ESIPT AND photophysics',
    'ESIPT AND "dual emission"',
    'ESIPT AND "dual fluorescence"',
    'ESIPT AND "large Stokes shift"',
    'ESIPT AND "tautomer fluorescence"',
    'ESIPT AND "keto emission"',
    'ESIPT AND "enol emission"',
    'ESIPT AND "normal emission"',
    'ESIPT AND "ultrafast proton transfer"',
]



# ========== SPECIFIC SEARCH QUERIES ==========

SEARCH_QUERIES_SPECIFIC: List[str] = [
    # Level 1: explicitly theoretical or computational ESIPT studies
    'ESIPT AND "theoretical study"',
    'ESIPT AND "computational study"',
    'ESIPT AND "theoretical investigation"',
    'ESIPT AND "computational investigation"',
    'ESIPT AND "quantum chemical calculation"',
    'ESIPT AND "quantum chemical study"',
    'ESIPT AND "electronic structure calculation"',
    'ESIPT AND "first-principles calculation"',
    'ESIPT AND "experimental and theoretical"',
    'ESIPT AND "experimental and computational"',
    'ESIPT AND "density functional theory"',
    'ESIPT AND DFT',
    'ESIPT AND "time-dependent density functional theory"',
    'ESIPT AND TDDFT',
    'ESIPT AND "TD-DFT"',
    'ESIPT AND "excited-state calculation"',

    # Level 2: direct structural and energetic evidence for proton transfer
    'ESIPT AND "excited-state geometry optimization"',
    'ESIPT AND "optimized excited-state geometry"',
    'ESIPT AND "S1 optimized geometry"',
    'ESIPT AND "excited-state minimum"',
    'ESIPT AND "proton-transferred geometry"',
    'ESIPT AND "keto tautomer geometry"',
    'ESIPT AND "hydrogen-bond strengthening"',
    'ESIPT AND "excited-state hydrogen-bond strengthening"',
    'ESIPT AND "bond-length analysis"',
    'ESIPT AND "O-H stretching frequency"',
    'ESIPT AND "potential energy surface"',
    'ESIPT AND "potential-energy surface"',
    'ESIPT AND "potential energy curve"',
    'ESIPT AND "proton-transfer coordinate"',
    'ESIPT AND "reaction coordinate"',
    'ESIPT AND "relaxed potential energy scan"',
    'ESIPT AND "transition-state calculation"',
    'ESIPT AND "intrinsic reaction coordinate"',
    'ESIPT AND IRC',
    'ESIPT AND "proton-transfer barrier"',
    'ESIPT AND "barrierless proton transfer"',

    # Level 3: calculated photophysics and electronic-structure evidence
    'ESIPT AND "enol excited state"',
    'ESIPT AND "keto excited state"',
    'ESIPT AND "enol and keto forms"',
    'ESIPT AND "normal and tautomer forms"',
    'ESIPT AND ("excited enol" OR "enol excited state") AND ("excited keto" OR "keto excited state")',
    'ESIPT AND "calculated absorption spectrum"',
    'ESIPT AND "calculated emission spectrum"',
    'ESIPT AND "simulated absorption spectrum"',
    'ESIPT AND "simulated emission spectrum"',
    'ESIPT AND "calculated emission wavelength"',
    'ESIPT AND "vertical excitation energy"',
    'ESIPT AND "adiabatic excitation energy"',
    'ESIPT AND "oscillator strength"',
    'ESIPT AND "natural transition orbital"',
    'ESIPT AND NTO',
    'ESIPT AND "hole-electron analysis"',
    'ESIPT AND "charge density difference"',
    'ESIPT AND "frontier molecular orbital"',
    'ESIPT AND "HOMO-LUMO"',
    'ESIPT AND "charge transfer character"',
    'ESIPT AND "natural bond orbital"',
    'ESIPT AND NBO',
    'ESIPT AND QTAIM',
    'ESIPT AND "bond critical point"',
    'ESIPT AND "reduced density gradient"',
    'ESIPT AND RDG',

    # Level 4: advanced electronic-structure and excited-state dynamics
    'ESIPT AND RI-CC2',
    'ESIPT AND CC2',
    'ESIPT AND ADC(2)',
    'ESIPT AND "EOM-CCSD"',
    'ESIPT AND CASSCF',
    'ESIPT AND CASPT2',
    'ESIPT AND "multireference calculation"',
    'ESIPT AND "ab initio calculation"',
    'ESIPT AND "nonadiabatic molecular dynamics"',
    'ESIPT AND "ab initio molecular dynamics"',
    'ESIPT AND AIMD',
    'ESIPT AND "excited-state molecular dynamics"',
    'ESIPT AND "surface hopping"',
    'ESIPT AND FSSH',
    'ESIPT AND "trajectory simulation"',
    'ESIPT AND "wavepacket dynamics"',
    'ESIPT AND "proton-transfer dynamics"',
    'ESIPT AND "proton-transfer lifetime"',
    'ESIPT AND "conical intersection"',
    'ESIPT AND "minimum-energy conical intersection"',
    'ESIPT AND MECI',
    'ESIPT AND "S1/S0 conical intersection"',
    'ESIPT AND "nonadiabatic coupling"',
    'ESIPT AND "internal conversion pathway"',
    'ESIPT AND "nonradiative decay pathway"',
    'ESIPT AND "competing photoisomerization"',
]


# ========== CLASSIFICATION RULES ==========

CATEGORY = {
    # Extended ESIPT terminology and equivalent descriptions
    "esipt_terms": [
        "excited-state proton transfer",
        "excited state proton transfer",
        "intramolecular proton transfer",
        "photoinduced proton transfer",
        "photo-induced proton transfer",
        "excited-state proton tautomerization",
        "excited state proton tautomerization",
        "excited-state phototautomerization",
        "excited state phototautomerization",
        "photoinduced proton tautomerization",
        "proton tautomerization",
        "phototautomerization",
        "enol-keto tautomerization",
        "enol-to-keto tautomerization",
        "keto-enol tautomerization",
        "enol-to-keto proton transfer",
        "enol-keto phototautomerization",
        "excited-state enol-keto tautomerization",
        "excited state enol-keto tautomerization",
    ],

    # Direct terms that explicitly indicate ESIPT
    "direct_esipt_terms": [
        "esipt",
        "excited-state intramolecular proton transfer",
        "excited state intramolecular proton transfer",
        "excited-state intramolecular proton-transfer",
        "excited state intramolecular proton-transfer",
        "intramolecular excited-state proton transfer",
        "intramolecular excited state proton transfer",
        "photoinduced intramolecular proton transfer",
        "photo-induced intramolecular proton transfer",
    ],

    # Required photophysical, emissive, or OLED context
    "background": [
        "fluorescence",
        "fluorescent",
        "photoluminescence",
        "photoluminescent",
        "emission",
        "emissive",
        "absorption",
        "excitation",
        "excited state",
        "excited-state",
        "stokes shift",
        "large stokes shift",
        "quantum yield",
        "fluorescence quantum yield",
        "photoluminescence quantum yield",
        "plqy",
        "fluorescence lifetime",
        "excited-state lifetime",
        "excited state lifetime",
        "radiative decay",
        "nonradiative decay",
        "non-radiative decay",
        "dual emission",
        "keto emission",
        "enol emission",
        "chromophore",
        "fluorophore",
        "luminophore",
        "photochromism",
        "solvatochromism",
        "oled",
        "organic light-emitting diode",
        "organic light emitting diode",
        "electroluminescence",
    ],

    # Output categories produced by the classification process
    "category": {
        # Review, perspective, and overview papers
        "review": [
            "review",
            "review article",
            "tutorial review",
            "comprehensive review",
            "perspective",
            "overview",
            "recent advances",
            "recent progress",
            "progress in",
            "advances in",
            "state of the art",
            "state-of-the-art",
        ],

        # Keywords indicating experimental evidence
        "experimental": [
            "experimental",
            "experimentally",
            "experimental results",
            "experimental investigation",
            "synthesized",
            "synthesis",
            "prepared",
            "characterized",
            "absorption spectrum",
            "absorption spectra",
            "uv-vis spectrum",
            "uv-vis spectra",
            "emission spectrum",
            "emission spectra",
            "fluorescence spectrum",
            "fluorescence spectra",
            "excitation spectrum",
            "excitation spectra",
            "quantum yield",
            "fluorescence quantum yield",
            "photoluminescence quantum yield",
            "plqy",
            "fluorescence lifetime",
            "time-resolved fluorescence",
            "time resolved fluorescence",
            "time-correlated single photon counting",
            "tcspc",
            "transient absorption",
            "transient absorption spectroscopy",
            "femtosecond spectroscopy",
            "femtosecond transient absorption",
            "ultrafast spectroscopy",
            "ultrafast dynamics",
            "pump-probe spectroscopy",
            "pump probe spectroscopy",
            "isotope effect",
            "kinetic isotope effect",
            "deuterium isotope",
            "deuterated",
            "temperature-dependent fluorescence",
            "temperature dependent fluorescence",
            "solvent-dependent fluorescence",
            "solvent dependent fluorescence",
            "solvatochromism",
            "dual emission",
            "large stokes shift",
            "single crystal",
            "single-crystal x-ray",
            "single crystal x-ray",
            "x-ray crystallography",
            "x-ray diffraction",
            "xrd",
            "nmr",
            "mass spectrometry",
            "electroluminescence",
            "external quantum efficiency",
            "eqe",
            "current efficiency",
            "power efficiency",
            "luminance",
        ],

        # Keywords indicating computational or theoretical evidence
        "computational": [
            "computational",
            "theoretical",
            "theoretical calculation",
            "quantum chemical calculation",
            "quantum chemistry",
            "density functional theory",
            "dft",
            "dft calculation",
            "dft calculations",
            "time-dependent density functional theory",
            "time dependent density functional theory",
            "td-dft",
            "tddft",
            "ab initio",
            "casscf",
            "caspt2",
            "cc2",
            "adc(2)",
            "eom-ccsd",
            "potential energy surface",
            "potential-energy surface",
            "pes",
            "excited-state optimization",
            "excited state optimization",
            "geometry optimization",
            "optimized geometry",
            "transition state",
            "transition-state",
            "energy barrier",
            "activation barrier",
            "proton transfer barrier",
            "proton-transfer barrier",
            "proton transfer coordinate",
            "reaction coordinate",
            "intrinsic reaction coordinate",
            "irc calculation",
            "frequency calculation",
            "vibrational frequency",
            "natural bond orbital",
            "nbo analysis",
            "atoms in molecules",
            "aim analysis",
            "qtaim",
            "reduced density gradient",
            "rdg analysis",
            "noncovalent interaction",
            "nci analysis",
            "molecular dynamics",
            "ab initio molecular dynamics",
            "aimd",
            "nonadiabatic dynamics",
            "surface hopping",
            "conical intersection",
            "minimum energy conical intersection",
            "meci",
            "electron density",
            "charge transfer",
            "frontier molecular orbital",
            "homo",
            "lumo",
            "oscillator strength",
            "vertical excitation",
            "excitation energy",
            "emission energy",
            "calculated spectrum",
            "simulated spectrum",
            "solvation model",
            "pcm",
            "cpcm",
            "smd",
        ],

        # This category does not require its own keyword list.
        # It is assigned when both experimental and computational
        # evidence are detected.
        "both": [],

        # ESIPT-related photophysical papers without clear evidence
        # of experimental or computational verification
        "general": [
            "mechanism",
            "photophysical properties",
            "photophysical behavior",
            "photophysical study",
            "excited-state behavior",
            "excited state behavior",
            "excited-state dynamics",
            "excited state dynamics",
            "proton transfer mechanism",
            "tautomerization mechanism",
            "hydrogen bonding",
            "intramolecular hydrogen bond",
            "intramolecular hydrogen bonding",
            "enol form",
            "keto form",
            "enol tautomer",
            "keto tautomer",
            "normal emission",
            "tautomer emission",
        ],
    },

    # Unrelated fields and topics that should be excluded
    "noise_field": [
        "battery",
        "batteries",
        "electrolyte",
        "solid electrolyte",
        "liquid electrolyte",
        "supercapacitor",
        "super-capacitor",
        "fuel cell",
        "electrocatalysis",
        "electrocatalyst",
        "oxygen evolution reaction",
        "hydrogen evolution reaction",
        "oxygen reduction reaction",
        "co2 reduction reaction",
        "orr",
        "oer",
        "her",
        "co2rr",
        "proton exchange membrane",
        "proton conducting membrane",
        "proton-conducting membrane",
        "proton conductor",
        "proton conductivity",
        "enzyme catalysis",
        "protein proton transfer",
        "proton pump",
        "membrane protein",
        "solar cell",
        "photocatalysis",
        "photocatalyst",
    ],
}


# ========== DOWNLOAD CATEGORIES ==========

DOWNLOAD_CATEGORIES: set[str] = {
    "experimental",
    "computational",
    "both",
    "general",
    "review",
}