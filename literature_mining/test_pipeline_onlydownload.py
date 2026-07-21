"""
Run only the full-text download and parsing stages.

Input:
    classified_records.json

Output:
    full_records.json

This script does NOT call OpenAlex and does NOT classify records again.

Typical usage from the project root:

    python3 -m literature_mining.pipeline_onlydownload

Test only 5 downloadable papers:

    python3 -m literature_mining.pipeline_onlydownload --limit 5

Each run deletes any existing full_records.json and creates a new one.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Sequence

from literature_mining.config import (
    CLASSIFIED_PAPERS_PATH,
    DOWNLOAD_CATEGORIES,
    ELSEVIER_API_KEY,
    FULL_RECORDS_PATH,
    WILEY_TDM_TOKEN,
)
from literature_mining.corpus_builder import load_raw_records
from literature_mining.parsers import parse_fulltext
from literature_mining.publisher_tdm import PublisherTDMDownloader


logger = logging.getLogger(__name__)




def save_full_records(records: List[Dict[str, Any]], path: Path) -> None:
    """Save the checkpoint atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")

    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(records, file, ensure_ascii=False, indent=4)
        file.write("\n")

    temporary_path.replace(path)


def upsert_result(
    results: List[Dict[str, Any]],
    result_index: Dict[str, int],
    result: Dict[str, Any],
) -> None:
    """Insert or replace a result by DOI."""
    doi = str(result.get("doi") or "").strip().lower()
    if not doi:
        return

    if doi in result_index:
        results[result_index[doi]] = result
    else:
        result_index[doi] = len(results)
        results.append(result)



def build_result_template(record: Any) -> Dict[str, Any]:
    """Convert one classified record to the enriched output structure."""
    return {
        **asdict(record),
        "download_status": "pending",
        "fulltext_path": None,
        "fulltext_format": None,
        "document": None,
        "error": None,
    }


def build_fulltext_corpus_only(
    classified_path: Path,
    output_path: Path,
    *,
    categories: Sequence[str],
    request_interval: float = 3.0,
    timeout: float = 180.0,
    limit: int | None = None,
) -> Path:
    """Read classified JSON, download full text, parse it, and save results."""
    if not classified_path.exists():
        raise FileNotFoundError(
            f"Classified JSON not found: {classified_path}\n"
            "Run classification first or pass --classified with the correct path."
        )

    records = load_raw_records(classified_path)
    allowed_categories = {
        category.strip() for category in categories if category.strip()
    }

    # Always start from a clean output file.
    final_output_path = output_path
    final_output_path.parent.mkdir(parents=True, exist_ok=True)

    if final_output_path.exists():
        final_output_path.unlink()
        print(f"Deleted existing output file: {final_output_path}")

    temporary_path = final_output_path.with_suffix(
        final_output_path.suffix + ".tmp"
    )
    if temporary_path.exists():
        temporary_path.unlink()

    full_records: List[Dict[str, Any]] = []
    result_index: Dict[str, int] = {}

    api_keys = {
        "elsevier": ELSEVIER_API_KEY or "",
        "wiley": WILEY_TDM_TOKEN or "",
    }

    downloader = PublisherTDMDownloader(
        api_keys=api_keys,
        request_interval=request_interval,
        timeout=timeout,
    )

    total_records = len(records)
    attempted_downloads = 0

    for position, record in enumerate(records, start=1):
        result = build_result_template(record)

        print(
            f"[{position}/{total_records}] "
            f"DOI={record.doi} | publisher={record.publisher or 'unknown'} "
            f"| category={record.category}"
        )

        if record.category not in allowed_categories:
            result["download_status"] = "skipped"
            result["error"] = (
                f"Category '{record.category}' is not included in "
                f"download categories: {sorted(allowed_categories)}"
            )
            upsert_result(full_records, result_index, result)
            save_full_records(full_records, final_output_path)
            continue

        if limit is not None and attempted_downloads >= limit:
            print(f"Reached --limit {limit}; stopping before the next download.")
            break

        attempted_downloads += 1

        try:
            fulltext_path = downloader.download_fulltext(
                doi=record.doi,
                publisher=record.publisher or "",
                journal=record.journal,
            )
        except Exception as exc:
            result["download_status"] = "download_failed"
            result["error"] = f"{type(exc).__name__}: {exc}"
            logger.exception("Downloader raised an exception for DOI %s", record.doi)
            upsert_result(full_records, result_index, result)
            save_full_records(full_records, final_output_path)
            continue

        if not fulltext_path:
            result["download_status"] = "download_failed"
            result["error"] = "Downloader did not return a full-text path."
            upsert_result(full_records, result_index, result)
            save_full_records(full_records, final_output_path)
            continue

        downloaded_path = Path(fulltext_path)

        if not downloaded_path.exists():
            result["download_status"] = "download_failed"
            result["fulltext_path"] = str(downloaded_path)
            result["error"] = (
                "Downloader returned a path, but the file does not exist."
            )
            upsert_result(full_records, result_index, result)
            save_full_records(full_records, final_output_path)
            continue

        result["download_status"] = "downloaded"
        result["fulltext_path"] = str(downloaded_path)

        try:
            parsed_document = parse_fulltext(
                file_path=str(downloaded_path),
                source=record.publisher or record.journal or "unknown",
            )
        except Exception as exc:
            result["download_status"] = "parse_failed"
            result["error"] = f"{type(exc).__name__}: {exc}"
            logger.exception("Parser failed for DOI %s", record.doi)
            upsert_result(full_records, result_index, result)
            save_full_records(full_records, final_output_path)
            continue

        result["download_status"] = "parsed"
        result["fulltext_format"] = parsed_document.get("format")
        result["document"] = parsed_document
        result["error"] = None

        upsert_result(full_records, result_index, result)
        save_full_records(full_records, final_output_path)

        print(
            f"  PARSED | format={result['fulltext_format']} "
            f"| path={result['fulltext_path']}"
        )

    status_counts: Dict[str, int] = {}
    for item in full_records:
        status = str(item.get("download_status") or "unknown")
        status_counts[status] = status_counts.get(status, 0) + 1

    print()
    print("Download/parse run finished.")
    print(f"Input classified file: {classified_path}")
    print(f"Output checkpoint: {final_output_path}")
    print(f"Download attempts in this run: {attempted_downloads}")
    print(f"Status counts: {status_counts}")

    return final_output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Read classified_records.json, download full text, parse PDF/XML, "
            "and save full_records.json without running OpenAlex."
        )
    )

    parser.add_argument(
        "--classified",
        type=Path,
        default=Path(CLASSIFIED_PAPERS_PATH),
        help=f"Input classified JSON. Default: {CLASSIFIED_PAPERS_PATH}",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(FULL_RECORDS_PATH),
        help=f"Output/checkpoint JSON. Default: {FULL_RECORDS_PATH}",
    )
    parser.add_argument(
        "--categories",
        nargs="+",
        default=sorted(DOWNLOAD_CATEGORIES),
        help=(
            "Categories allowed for download. "
            f"Default: {sorted(DOWNLOAD_CATEGORIES)}"
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of download attempts for this run.",
    )
    parser.add_argument(
        "--request-interval",
        type=float,
        default=3.0,
        help="Delay between publisher requests in seconds. Default: 3.0",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=180.0,
        help="Downloader timeout in seconds. Default: 180",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be greater than 0.")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    build_fulltext_corpus_only(
        classified_path=args.classified,
        output_path=args.output,
        categories=args.categories,
        request_interval=args.request_interval,
        timeout=args.timeout,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()