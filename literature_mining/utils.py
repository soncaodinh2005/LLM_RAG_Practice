from pathlib import Path
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set
import json

@dataclass
class OpenAlexWorkRecord:
    openalex_id: str
    doi: str
    title: str
    journal: str
    publisher: Optional[str]
    year: Optional[int]
    work_type: Optional[str]
    source_query: str
    query_group: str
    category: str
    abstract: Optional[str]
    matched_terms: Dict[str, List[str]] = field(default_factory=dict)

def normalize_doi(doi: str | None) -> str | None:
    if not doi:
        return None

    doi = doi.strip().lower()

    prefixes = (
        "https://doi.org/",
        "http://doi.org/",
        "http://dx.doi.org/",
        "doi:",
    )

    for prefix in prefixes:
        if doi.startswith(prefix):
            doi = doi[len(prefix):]

    return doi.strip() or None


def reconstruct_abstract(
    inverted_index: dict[str, list[int]] | None,
) -> str:
    if not inverted_index:
        return ""

    indexed_words: list[tuple[int, str]] = []

    for word, positions in inverted_index.items():
        for position in positions:
            indexed_words.append((position, word))

    indexed_words.sort(key=lambda item: item[0])

    return " ".join(word for _, word in indexed_words)

def _get_available_output_path(path: Path) -> Path:
    """
    Generate a unique output path by appending a counter if the file exists.
    """
    counter = 1
    output_path = path

    while output_path.exists():
        output_path = path.with_name(f"{path.stem}_{counter}{path.suffix}")
        counter += 1

    return output_path

def load_raw_records(path: Path) -> List[OpenAlexWorkRecord]:
    """
    Read OpenAlex records from a JSON file.
    """
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, list):
        raise ValueError("The input JSON must contain a list of records.")

    records: List[OpenAlexWorkRecord] = []
    for item in data:
        if not isinstance(item, dict):
            continue

        doi = normalize_doi(item.get("doi"))
        if not doi:
            continue

        records.append(
            OpenAlexWorkRecord(
                openalex_id=item.get("openalex_id") or "",
                doi=doi,
                title=item.get("title") or "",
                journal=item.get("journal") or "",
                publisher=item.get("publisher"),
                year=item.get("year"),
                work_type=item.get("work_type"),
                source_query=item.get("source_query") or "",
                query_group=item.get("query_group") or "",
                category=item.get("category") or "unclassified",
                abstract=item.get("abstract"),
                matched_terms=item.get("matched_terms") or {},
            )
        )

    return records