"""
Run the complete literature mining and full-text processing pipeline.

Pipeline:
1. Discover records from OpenAlex.
2. Save raw OpenAlex records.
3. Classify records from title and abstract.
4. Read classified records.
5. Download full text using publisher routing.
6. Parse downloaded PDF/XML files.
7. Save enriched full-text records.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List

from literature_mining.api_openalex import (
    discover_dois_openalex_from_whitelist,
    save_openalex_records,
)
from literature_mining.config import (
    CLASSIFIED_PAPERS_PATH,
    DOWNLOAD_CATEGORIES,
    ELSEVIER_API_KEY,
    FULL_RECORDS_PATH,
    PAPERS_PATH,
    WHITELIST_JOURNALS_PATH,
    WILEY_TDM_TOKEN,
)
from literature_mining.corpus_builder import (
    build_corpus,
    load_raw_records,
)
from literature_mining.parsers import parse_fulltext
from literature_mining.publisher_tdm import PublisherTDMDownloader
from literature_mining.utils import _get_available_output_path


def save_full_records(
    records: List[Dict[str, Any]],
    path: Path,
) -> None:
    """
    Save full-text processing results to JSON.

    This function overwrites the same pipeline output path so that it can
    also be used as a checkpoint while the pipeline is running.
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(records, file, ensure_ascii=False, indent=4)
        file.write("\n")


def build_fulltext_corpus(
    classified_path: Path,
    output_path: Path,
) -> Path:
    """
    Read classified records, download their full text, parse the downloaded
    files, and save the combined metadata and parsed document structure.
    """
    records = load_raw_records(classified_path)

    api_keys = {
        "elsevier": ELSEVIER_API_KEY or "",
        "wiley": WILEY_TDM_TOKEN or "",
    }

    downloader = PublisherTDMDownloader(
        api_keys=api_keys,
        request_interval=3.0,
        timeout=180.0,
    )

    final_output_path = _get_available_output_path(output_path)
    full_records: List[Dict[str, Any]] = []

    total_records = len(records)

    for index, record in enumerate(records, start=1):
        print(
            f"[{index}/{total_records}] "
            f"Processing DOI: {record.doi} "
            f"| category={record.category}"
        )

        result: Dict[str, Any] = {
            **asdict(record),
            "download_status": "pending",
            "fulltext_path": None,
            "fulltext_format": None,
            "document": None,
            "error": None,
        }

        # Không tải các bài đã bị phân loại là noise_field hoặc other.
        if record.category not in DOWNLOAD_CATEGORIES:
            result["download_status"] = "skipped"
            result["error"] = (
                f"Category '{record.category}' is not included "
                "in DOWNLOAD_CATEGORIES."
            )

            full_records.append(result)
            save_full_records(full_records, final_output_path)
            continue

        # -----------------------------
        # Download full text
        # -----------------------------
        try:
            fulltext_path = downloader.download_fulltext(
                doi=record.doi,
                publisher=record.publisher or "",
                journal=record.journal,
            )
        except Exception as exc:
            result["download_status"] = "download_failed"
            result["error"] = f"{type(exc).__name__}: {exc}"

            full_records.append(result)
            save_full_records(full_records, final_output_path)
            continue

        if not fulltext_path:
            result["download_status"] = "download_failed"
            result["error"] = "Downloader did not return a full-text path."

            full_records.append(result)
            save_full_records(full_records, final_output_path)
            continue

        result["download_status"] = "downloaded"
        result["fulltext_path"] = fulltext_path

        # -----------------------------
        # Parse downloaded PDF/XML
        # -----------------------------
        try:
            parsed_document = parse_fulltext(
                file_path=fulltext_path,
                source=record.publisher or record.journal or "unknown",
            )
        except Exception as exc:
            result["download_status"] = "parse_failed"
            result["error"] = f"{type(exc).__name__}: {exc}"

            full_records.append(result)
            save_full_records(full_records, final_output_path)
            continue

        result["download_status"] = "parsed"
        result["fulltext_format"] = parsed_document.get("format")
        result["document"] = parsed_document

        full_records.append(result)

        # Checkpoint sau mỗi bài để không mất toàn bộ dữ liệu nếu bị ngắt.
        save_full_records(full_records, final_output_path)

    return final_output_path


def main() -> None:
    """
    Run discovery, classification, full-text download, and parsing.
    """

    # Step 1: Discover DOI records from OpenAlex.
    records = discover_dois_openalex_from_whitelist(
        Path(WHITELIST_JOURNALS_PATH)
    )

    # Step 2: Save raw OpenAlex metadata.
    raw_path = save_openalex_records(
        records,
        Path(PAPERS_PATH),
    )

    # Step 3: Classify records using title and abstract.
    classified_path = build_corpus(
        raw_path,
        Path(CLASSIFIED_PAPERS_PATH),
    )

    # Step 4: Read classified JSON, download full text, and parse it.
    full_records_path = build_fulltext_corpus(
        classified_path,
        Path(FULL_RECORDS_PATH),
    )

    print()
    print(f"Discovered {len(records)} unique DOI records.")
    print(f"Saved raw OpenAlex records to: {raw_path}")
    print(f"Saved classified records to: {classified_path}")
    print(f"Saved parsed full-text records to: {full_records_path}")


if __name__ == "__main__":
    main()