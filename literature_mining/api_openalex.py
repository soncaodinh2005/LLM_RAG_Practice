"""
OpenAlex API client for discovering ESIPT literature records.

This module:
1. Reads API and search settings from ``config.py``.
2. Loads selected journals from the whitelist file.
3. Searches the OpenAlex ``/works`` endpoint with cursor pagination.
4. Deduplicates and normalizes discovered DOIs.
5. Converts results into ``OpenAlexWorkRecord`` objects.
6. Saves raw records to the JSON path configured by ``PAPERS_PATH``.
"""

from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set

from literature_mining.utils import OpenAlexWorkRecord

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
    OPENALEX_MAILTO,
)
from literature_mining.utils import normalize_doi, reconstruct_abstract

OPENALEX_WORKS_URL = "https://api.openalex.org/works"
MAX_OPENALEX_PER_PAGE = 100
MAX_WORKS_PER_QUERY = 300


def _load_whitelist_for_openalex(path: Path) -> List[Dict[str, str]]:
    """
    Load journal whitelist and return journal names and ISSNs.
    """
    rows: List[Dict[str, str]] = []
    if not path.exists():
        raise FileNotFoundError(f"[WARN] Whitelist file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        reader = csv.DictReader(file)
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
    Build the OpenAlex filter for one ISSN and the configured year range.
    """
    filters = [
        f"primary_location.source.issn:{issn}",
        f"from_publication_date:{YEAR_START}-01-01",
        f"to_publication_date:{YEAR_END}-12-31",
    ]
    if HAS_ABSTRACT:
        filters.append("has_abstract:true")
    return ",".join(filters)


def _iterate_openalex(
    issn: str, query: str, max_works: int = MAX_WORKS_PER_QUERY
) -> Iterable[Dict]:
    """
    Iterate over OpenAlex works for one ISSN and query.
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
    if OPENALEX_MAILTO:
        params_base["mailto"] = OPENALEX_MAILTO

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
    Discover OpenAlex records from journals listed in a whitelist.
    """
    journals = _load_whitelist_for_openalex(whitelist_csv)
    records: List[OpenAlexWorkRecord] = []
    seen_dois: Set[str] = set()
    queries = list(dict.fromkeys(SEARCH_QUERIES_GENERAL + SEARCH_QUERIES_SPECIFIC))

    journal_iter: Iterable[Dict[str, str]]
    if tqdm is not None:
        journal_iter = tqdm(journals, desc="OpenAlex DOI discovery", unit="journal")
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

                    openalex_id = (work.get("id") or "").removeprefix("https://openalex.org/")
                    title = (work.get("title") or work.get("display_name") or "").strip()
                    query_group = "specific" if query in SEARCH_QUERIES_SPECIFIC else "general"
                    primary_location = work.get("primary_location") or {}
                    source = primary_location.get("source") or {}
                    publisher = source.get("host_organization_name")

                    if not publisher:
                        publisher = source.get("publisher")
                    if not publisher:
                        host_venue = work.get("host_venue") or {}
                        publisher = host_venue.get("publisher")
                    if isinstance(publisher, list):
                        publisher = "; ".join(str(value).strip() for value in publisher if value)

                    journal_name = source.get("display_name") or journal_name_whitelist
                    abstract = reconstruct_abstract(work.get("abstract_inverted_index"))
                    seen_dois.add(doi)
                    records.append(
                        OpenAlexWorkRecord(
                            openalex_id=openalex_id,
                            doi=doi,
                            title=title,
                            journal=journal_name,
                            publisher=publisher or None,
                            year=work.get("publication_year"),
                            work_type=work.get("type"),
                            source_query=query,
                            query_group=query_group,
                            category="unclassified",
                            abstract=abstract or None,
                            matched_terms={},
                        )
                    )

            except requests.RequestException as exc:
                print(
                    f"[WARNING] OpenAlex request failed | "
                    f"journal={journal_name_whitelist} | query={query!r} | error={exc}"
                )
            except ValueError as exc:
                print(
                    f"[WARNING] Invalid OpenAlex response | "
                    f"journal={journal_name_whitelist} | query={query!r} | error={exc}"
                )

            time.sleep(REQUEST_DELAY)

    return records


def _get_available_output_path(path: Path) -> Path:
    """Return the canonical output path used by the resumable pipeline."""
    return path

def save_openalex_records(records: List[OpenAlexWorkRecord], path: Path) -> Path:
    """
    Save raw OpenAlex records to a formatted JSON file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    output_path = _get_available_output_path(path)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump([asdict(record) for record in records], file, ensure_ascii=False, indent=4)
        file.write("\n")
    temporary_path.replace(output_path)
    return output_path


def main() -> None:
    """
    Run OpenAlex discovery and save the raw records.
    """
    records = discover_dois_openalex_from_whitelist(Path(WHITELIST_JOURNALS_PATH))
    saved_path = save_openalex_records(records, Path(PAPERS_PATH))
    print(f"Records discovered : {len(records)}")
    print(f"Output file        : {saved_path}")


if __name__ == "__main__":
    main()