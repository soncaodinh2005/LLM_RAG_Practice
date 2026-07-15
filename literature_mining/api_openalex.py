"""OpenAlex API client for discovering OLED literature DOIs.

This module:
1. Reads API and search settings from ``config.py``.
2. Loads selected journals from the whitelist file.
3. Searches the OpenAlex ``/works`` endpoint with cursor pagination.
4. Deduplicates and normalizes discovered DOIs.
5. Converts results into ``OpenAlexWorkRecord`` objects.
6. Saves the records to the JSONL path configured by ``PAPERS_PATH``.
"""

from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set

import requests

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

from literature_mining.config import (
    HAS_ABSTRACT,
    OPENALEX_API_KEY,
    PAPERS_PATH,
    PER_PAGE,
    REQUEST_DELAY,
    REQUEST_TIMEOUT,
    SEARCH_QUERIES_GENERAL,
    SEARCH_QUERIES_SPECIFIC,
    WHITELIST_JOURNALS_PATH,
    YEAR_END,
    YEAR_START,
)
from literature_mining.utils import (normalize_doi, reconstruct_abstract)

OPENALEX_WORKS_URL = "https://api.openalex.org/works"
MAX_OPENALEX_PER_PAGE = 100
MAX_WORKS_PER_QUERY = 300


@dataclass
class OpenAlexWorkRecord:
    doi: str
    journal: str
    publisher: Optional[str]
    year: Optional[int]
    work_type: Optional[str]
    source_query: str
    category: str
    abstract: Optional[str] = None


def _load_whitelist_for_openalex(path: Path) -> List[Dict[str, str]]:
    """
    Load journal whitelist and return a list of dicts with journal_name and issn.
    Only selected=true entries are returned.
    """
    rows: List[Dict[str, str]] = []
    if not path.exists():
        raise FileNotFoundError(f"Whitelist file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("selected", "").strip().lower() != "true":
                continue
            name = (row.get("journal_name") or "").strip()
            issn = (row.get("issn") or "").strip()
            if not name or not issn:
                continue
            rows.append({"journal_name": name, "issn": issn})
    return rows


def _build_openalex_filter(issn: str) -> str:
    """
    Build OpenAlex filter string for a given ISSN and year range.
    """
    filters = [
        f"primary_location.source.issn:{issn}",
        f"from_publication_date:{YEAR_START}-01-01",
        f"to_publication_date:{YEAR_END}-12-31",
    ]
    if HAS_ABSTRACT:
        filters.append("has_abstract:true")
    return ",".join(filters)


def _classify_openalex_work(work: Dict, query: str) -> str:
    """
    Classify an OpenAlex work based on the query group.
    """
    if query in SEARCH_QUERIES_GENERAL:
        return "target_general"
    if query in SEARCH_QUERIES_SPECIFIC:
        return "target_specific"
    return "other"


def _iterate_openalex(
    issn: str, query: str, max_works: int = MAX_WORKS_PER_QUERY
) -> Iterable[Dict]:
    """
    Iterate over OpenAlex works for a given ISSN and query.
    """
    if max_works <= 0:
        return

    per_page = min(max(1, PER_PAGE), MAX_OPENALEX_PER_PAGE)
    cursor = "*"
    fetched = 0

    params_base = {
        "search": query,
        "filter": _build_openalex_filter(issn),
        "per-page": str(per_page),
    }
    if OPENALEX_API_KEY:
        params_base["api_key"] = OPENALEX_API_KEY

    while True:
        params = dict(params_base)
        params["cursor"] = cursor
        response = requests.get(
            OPENALEX_WORKS_URL,
            params=params,
            timeout=REQUEST_TIMEOUT,
        )
        response.raise_for_status()
        data = response.json()
        results = data.get("results") or []
        if not results:
            break

        for work in results:
            yield work
            fetched += 1
            if fetched >= max_works:
                return

        cursor = data.get("meta", {}).get("next_cursor")
        if not cursor:
            break
        time.sleep(REQUEST_DELAY)


def discover_dois_openalex_from_whitelist(
    whitelist_csv: Path,
) -> List[OpenAlexWorkRecord]:
    """
    Discover DOIs from journals listed in a whitelist using OpenAlex.
    """
    journals = _load_whitelist_for_openalex(whitelist_csv)
    records: List[OpenAlexWorkRecord] = []
    seen_dois: Set[str] = set()
    queries = list(
        dict.fromkeys(
            SEARCH_QUERIES_GENERAL + SEARCH_QUERIES_SPECIFIC
        )
    )

    journal_iter: Iterable[Dict[str, str]]
    if tqdm is not None:
        journal_iter = tqdm(
            journals,
            desc="OpenAlex DOI discovery",
            unit="journal",
        )
    else:
        journal_iter = journals

    for journal in journal_iter:
        journal_name_whitelist = journal["journal_name"]
        issn = journal["issn"]

        for query in queries:
            try:
                for work in _iterate_openalex(issn, query):
                    doi = normalize_doi(work.get("doi"))
                    if not doi or doi in seen_dois:
                        continue

                    category = _classify_openalex_work(work, query)
                    if category == "other":
                        continue

                    primary_location = work.get("primary_location") or {}
                    source = primary_location.get("source") or {}
                    publisher = source.get("host_organization_name")

                    if not publisher:
                        publisher = source.get("publisher")

                    if not publisher:
                        host_venue = work.get("host_venue") or {}
                        publisher = host_venue.get("publisher")

                    if isinstance(publisher, list):
                        publisher = "; ".join(
                            str(value).strip()
                            for value in publisher
                            if value
                        )

                    journal_name = (
                        source.get("display_name")
                        or journal_name_whitelist
                    )
                    year = work.get("publication_year")
                    work_type = work.get("type")

                    abstract = reconstruct_abstract(
                        work.get("abstract_inverted_index")
                    )

                    seen_dois.add(doi)
                    records.append(
                        OpenAlexWorkRecord(
                            doi=doi,
                            journal=journal_name,
                            publisher=publisher or None,
                            year=year,
                            work_type=work_type,
                            source_query=query,
                            category=category,
                            abstract=abstract or None,
                        )
                    )

            except requests.RequestException as exc:
                print(
                    f"[WARN] OpenAlex request failed for "
                    f"{journal_name_whitelist} / '{query}': {exc}"
                )
            except ValueError as exc:
                print(
                    f"[WARN] Invalid OpenAlex response for "
                    f"{journal_name_whitelist} / '{query}': {exc}"
                )

            time.sleep(REQUEST_DELAY)

    return records


def _get_available_output_path(path: Path) -> Path:
    """
    Return the original path or a numbered path if the file already exists.
    """
    if not path.exists():
        return path

    index = 1
    while True:
        numbered_path = path.with_name(
            f"{path.stem}_{index}{path.suffix}"
        )
        if not numbered_path.exists():
            return numbered_path
        index += 1


def save_openalex_records(
    records: List[OpenAlexWorkRecord], path: Path
) -> Path:
    """
    Save OpenAlex work records to a formatted JSON file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    output_path = _get_available_output_path(path)

    data = [asdict(record) for record in records]

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False,indent=4)
        f.write("\n")

    return output_path


def main() -> None:
    """
    Run OpenAlex DOI discovery and save the resulting records.
    """
    whitelist_path = Path(WHITELIST_JOURNALS_PATH)
    output_path = Path(PAPERS_PATH)

    records = discover_dois_openalex_from_whitelist(whitelist_path)
    saved_path = save_openalex_records(records, output_path)

    print(f"Discovered {len(records)} unique DOI records.")
    print(f"Saved RAW OpenAlex records to: {saved_path}")


if __name__ == "__main__":
    main()