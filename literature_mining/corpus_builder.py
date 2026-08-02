"""
1. Read raw OpenAlex work records from a JSON file.
2. Dedupe the records based on DOI.
3. Classify the records using CATEGORY from config.py.
4. Save the classified records to a JSON file.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from pathlib import Path
from typing import List, Set

from literature_mining.api_openalex import OpenAlexWorkRecord
from literature_mining.config import CATEGORY, CLASSIFIED_PAPERS_PATH, PAPERS_PATH
from literature_mining.utils import (normalize_doi, _get_available_output_path, load_raw_records)


def _contains_term(text: str, term: str) -> bool:
    """
    Match phrases normally and short terms using word boundaries.
    """
    term = term.lower().strip()

    if term in {"her", "oer", "orr", "aim"}:
        return re.search(rf"\b{re.escape(term.upper())}\b", text) is not None

    text = text.lower()
    if len(term) <= 6 and " " not in term:
        return re.search(rf"\b{re.escape(term)}\b", text) is not None

    return term in text


def _find_matched_terms(text: str, terms: List[str]) -> List[str]:
    """
    Return all configured terms found in the input text.
    """
    return [term for term in terms if _contains_term(text, term)]


def classify_record(record: OpenAlexWorkRecord) -> None:
    """
    Classify one OpenAlex record using the configured ESIPT categories.

    Classification order:
        1. noise_field
        2. direct_esipt_terms
        3. background
        4. review, both, experimental, computational, or general
    """
    title = record.title
    abstract = record.abstract or ""
    full_text = f"{title} {abstract}"
    category_terms = CATEGORY["category"]
    matched_terms = {
        "noise_field": _find_matched_terms(full_text, CATEGORY["noise_field"]),
        "direct_esipt_terms": _find_matched_terms(full_text, CATEGORY["direct_esipt_terms"]),
        "esipt_terms": _find_matched_terms(full_text, CATEGORY["esipt_terms"]),
        "background": _find_matched_terms(full_text, CATEGORY["background"]),
        "review": _find_matched_terms(title, category_terms["review"]),
        "experimental": _find_matched_terms(full_text, category_terms["experimental"]),
        "computational": _find_matched_terms(full_text, category_terms["computational"]),
        "general": _find_matched_terms(full_text, category_terms["general"]),
    }
    record.matched_terms = matched_terms

    if matched_terms["noise_field"]:
        record.category = "noise_field"
        return
    if not matched_terms["direct_esipt_terms"]:
        record.category = "other"
        return
    if not matched_terms["background"]:
        record.category = "other"
        return
    if (record.work_type or "").lower() == "review" or matched_terms["review"]:
        record.category = "review"
        return

    has_experimental = bool(matched_terms["experimental"])
    has_computational = bool(matched_terms["computational"])

    if has_experimental and has_computational:
        record.category = "both"
    elif has_experimental:
        record.category = "experimental"
    elif has_computational:
        record.category = "computational"
    else:
        record.category = "general"

def classify_records(records: List[OpenAlexWorkRecord]) -> None:
    """
    Classify all OpenAlex work records in place.
    """
    for record in records:
        classify_record(record)


def save_records(records: List[OpenAlexWorkRecord], path: Path) -> Path:
    """
    Save classified records to a formatted JSON file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    output_path = _get_available_output_path(path)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump([asdict(record) for record in records], file, ensure_ascii=False, indent=4)
        file.write("\n")

    return output_path


def build_corpus(input_path: Path, output_path: Path) -> Path:
    """
    Load, dedupe, classify, and save OpenAlex records.
    """
    records = load_raw_records(input_path)
    classify_records(records)
    return save_records(records, output_path)


def main() -> None:
    """
    Build the classified literature corpus from the configured raw file.
    """
    records = load_raw_records(Path(PAPERS_PATH))
    classify_records(records)
    saved_path = save_records(records, Path(CLASSIFIED_PAPERS_PATH))
    print(f"Records classified : {len(records)}")
    print(f"Output file        : {saved_path}")


if __name__ == "__main__":
    main()