import re
from typing import Any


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
