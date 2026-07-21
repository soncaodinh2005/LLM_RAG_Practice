from pathlib import Path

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