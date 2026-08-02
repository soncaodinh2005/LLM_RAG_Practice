import json
import math
import os
import re
import unicodedata
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional

import pymupdf as fitz
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag.config import (
    AFFILIATION_PATTERN,
    BLOCKED_SECTIONS,
    CHUNK_OVERLAP_CHARACTERS,
    MAX_CHUNK_CHARACTERS,
    MIN_CHUNK_CHARACTERS,
    MIN_FIGURE_CAPTION_CHARACTERS,
    MIN_TABLE_CHARACTERS,
    NOISE_LINE_PATTERN,
    PUBLICATION_LABELS,
    RAG_CHUNKS_PATH,
    RAG_READY_RECORDS_PATH,
    RENDER_FIGURE_PAGE_IMAGES,
    SCIENTIFIC_PATTERN,
    TEXT_CHUNK_SEPARATORS,
)

def _build_bm25_scores(records: List[Dict[str, Any]]) -> Dict[str, float]:
    """Build corpus-level BM25 evidence for dehyphenation."""
    documents, lengths = [], []

    for record in records:
        document = record.get("document")
        if not isinstance(document, dict):
            document = record
        texts = [str(record.get("title") or ""), str(record.get("abstract") or "")]
        texts.extend(
            str(paragraph.get("text") or "")
            for section in document.get("sections", [])
            for paragraph in section.get("paragraphs", [])
        )
        for text in texts:
            text = re.sub(r"([A-Za-z]{2,})[-‐‑]\s*\n\s*([a-z]{2,})", " ", text)
            tokens = [token.lower() for token in re.findall(r"[A-Za-z]+(?:[-‐‑][A-Za-z]+)*", text)]
            if tokens:
                documents.append(Counter(tokens))
                lengths.append(len(tokens))

    if not documents:
        return {}

    # Okapi BM25: Robertson et al. (1994), DOI: 10.6028/NIST.SP.500-225.routing-city.
    document_count = len(documents)
    average_length = sum(lengths) / document_count
    document_frequency = Counter(term for frequencies in documents for term in frequencies)
    scores = {}

    for term, frequency in document_frequency.items():
        idf = math.log(1 + (document_count - frequency + 0.5) / (frequency + 0.5))
        scores[term] = sum(
            idf * count * 2.5 / (count + 1.5 * (0.25 + 0.75 * length / average_length))
            for frequencies, length in zip(documents, lengths)
            if (count := frequencies.get(term, 0))
        )

    return scores


def choose_dehyphenation(match: re.Match[str], scores: Dict[str, float], stats: Dict[str, int]) -> str:
    """Choose joined or hyphenated form."""
    left, right = match.groups()
    joined, hyphenated = left + right, f"{left}-{right}"
    use_hyphen = scores.get(hyphenated.lower(), 0) > scores.get(joined.lower(), 0)
    result = hyphenated if use_hyphen else joined
    key = "hyphenated" if use_hyphen else "joined"
    stats[key] = stats.get(key, 0) + 1
    return result


def filter_noise(
    text: str,
    sections: Optional[List[Dict[str, Any]]] = None,
    section: str = "",
    context_type: str = "text",
    page_index: Optional[int] = None,
    title: str = "",
) -> str:
    """Remove repeated headers/footers, publication labels, affiliations, references and author blocks."""
    text = str(text or "").replace("\r", "\n").strip()
    if not text:
        return text

    compact = lambda value: re.sub(
        r"[^a-z0-9]+",
        " ",
        unicodedata.normalize("NFKD", str(value or "")).encode("ascii", "ignore").decode().lower(),
    ).strip()
    normalize = lambda value: re.sub(r"\s+", " ", str(value or "")).strip()
    normalized = normalize(text)
    compact_text = compact(normalized)
    normalized_section = compact(section)
    repeated_counts: Dict[str, int] = {}

    for sec in sections or []:
        for paragraph in sec.get("paragraphs", []):
            key = re.sub(r"\d+", "#", normalize(paragraph.get("text")).lower())
            if key and len(key) <= 250:
                repeated_counts[key] = repeated_counts.get(key, 0) + 1

    if context_type == "section":
        is_noise = (
            not compact_text
            or compact_text in PUBLICATION_LABELS
            or len(normalized) > 220
            or sum(char.isdigit() for char in normalized) / max(1, len(normalized)) >= 0.40
            or re.search(r"https?://|doi\.org|©|\bcopyright\b", normalized, re.I)
            or re.fullmatch(r"[\d\s,.;:()/–—\-]+", normalized)
            or re.search(r"\b\d+\s*\(\d+\s+of\s+\d+\)\b", normalized, re.I)
            or (
                re.search(r"\b(?:19|20)\d{2}\b", normalized)
                and re.search(r"\b(?:journal|chem|acs|wiley|elsevier|springer|rsc|materials|interfaces)\b", normalized, re.I)
            )
        )
        return "" if is_noise else normalized

    if context_type == "text" and normalized_section.startswith(BLOCKED_SECTIONS):
        return ""

    repeated_key = re.sub(r"\d+", "#", normalized.lower())
    if len(repeated_key) <= 250 and repeated_counts.get(repeated_key, 0) >= 3:
        return ""

    if context_type == "figure":
        caption = re.sub(
            r"\s*(?:(?:reproduced|adapted) with permission|copyright\s*©?\s*\d{4}).*$",
            "",
            normalized,
            flags=re.I,
        ).strip()
        return caption if re.match(r"^(?:figure|fig\.|scheme)\s*\d+[A-Za-z]?(?:[.:]|\s)\s*\S+", caption, re.I) else ""

    if re.match(r"^(?:figure|fig\.|scheme)\s*\d+", normalized, re.I):
        return ""
    if len(normalized) <= 900 and re.search(r"\borcid\b|\be-?mail\s*:|[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", normalized, re.I):
        return ""

    lines = []
    for line in map(str.strip, text.splitlines()):
        key = compact(line)
        if (
            not key
            or NOISE_LINE_PATTERN.search(line)
            or key in PUBLICATION_LABELS
            or key.startswith(("access ", "metrics ", "article recommendation"))
            or (
                page_index == 0
                and len(line) <= 240
                and AFFILIATION_PATTERN.search(line)
                and not re.search(r"[.!?]$", line)
            )
        ):
            continue
        lines.append(line)

    cleaned = "\n".join(lines).strip()
    if not cleaned:
        return ""

    references = len(re.findall(r"(?:^|\s)(?:\[\d+\]|\(\d+\))", cleaned))
    citations = len(re.findall(r"\b(?:19|20)\d{2}\s*,\s*\d+\s*,\s*\d+", cleaned))
    if citations >= 2 or (references and citations):
        return ""
    if page_index != 0 or SCIENTIFIC_PATTERN.search(cleaned):
        return cleaned

    if title and len(cleaned) <= 500:
        title_words = set(re.findall(r"[a-z0-9]{3,}", compact(title)))
        cleaned_words = set(re.findall(r"[a-z0-9]{3,}", compact(cleaned)))
        overlap = len(title_words & cleaned_words) / max(1, len(title_words))
        if overlap >= 0.80 and (len(cleaned_words) <= 20 or not re.search(r"[.!?]$", cleaned)):
            return ""

    if len(cleaned) <= 800:
        names = re.findall(
            r"\b[A-Z][a-zÀ-ÖØ-öø-ÿ’'\-]{1,}(?:\s+(?:[A-Z]\.|[A-Z][a-zÀ-ÖØ-öø-ÿ’'\-]{1,})){1,2}\b",
            cleaned,
        )
        tokens = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ’'\-]+", cleaned)
        proper_ratio = sum(token[:1].isupper() for token in tokens) / max(1, len(tokens))
        if AFFILIATION_PATTERN.search(cleaned) or (
            len(names) >= 3
            and proper_ratio >= 0.35
            and len(re.findall(r"[.!?](?:\s|$)", cleaned)) <= 1
        ):
            return ""

    return cleaned


def build_section_chunks(
    document: Dict[str, Any],
    doi: str,
    source: str,
    base_metadata: Dict[str, Any],
    scores: Dict[str, float],
    dehyphenation_stats: Dict[str, int],
    max_chars: int = MAX_CHUNK_CHARACTERS,
    chunk_overlap: int = CHUNK_OVERLAP_CHARACTERS,
) -> List[Dict[str, Any]]:
    """Clean and split sections into LangChain text chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=max_chars,
        chunk_overlap=chunk_overlap,
        separators=TEXT_CHUNK_SEPARATORS,
        keep_separator="end",
        add_start_index=True,
        strip_whitespace=True,
        length_function=len,
    )
    chunks = []
    sections = document.get("sections", [])

    for section in sections:
        section_name = filter_noise(
            section.get("name", "Section"),
            sections=sections,
            context_type="section",
        )
        if not section_name:
            continue

        texts, spans, cursor = [], [], 0
        for paragraph in section.get("paragraphs", []):
            text = filter_noise(
                paragraph.get("text", ""),
                sections=sections,
                section=section_name,
                page_index=paragraph.get("page"),
                title=base_metadata.get("title", ""),
            )
            if not text:
                continue

            text = re.sub(
                r"([A-Za-z]{2,})[-‐‑]\s*\n\s*([a-z]{2,})",
                lambda match: choose_dehyphenation(match, scores, dehyphenation_stats),
                text,
            )
            start = cursor + (2 if texts else 0)
            cursor = start + len(text)
            texts.append(text)
            spans.append(
                {
                    "section": section_name,
                    "paragraph_id": paragraph.get("id"),
                    "page_index": paragraph.get("page"),
                    "start_index": start,
                    "end_index": cursor,
                }
            )

        if not texts:
            continue

        for split in splitter.create_documents(["\n\n".join(texts)]):
            text = split.page_content.strip()
            if not text:
                continue
            start = int(split.metadata.get("start_index", 0))
            end = start + len(text)
            chunks.append(
                {
                    "chunk_id": f"{doi}_chunk_{len(chunks)+1}",
                    "doi": doi,
                    "source": source,
                    "text": text,
                    "metadata": {
                        **base_metadata,
                        "paragraphs": [
                            {key: span.get(key) for key in ("section", "paragraph_id", "page_index")}
                            for span in spans
                            if span["start_index"] < end and span["end_index"] > start
                        ],
                        "context_type": "text",
                        "section": section_name,
                        "start_index": start,
                        "end_index": end,
                    },
                }
            )

    return chunks


def merge_short_chunks(
    chunks: List[Dict[str, Any]],
    min_chars: int = MIN_CHUNK_CHARACTERS,
    max_chars: int = MAX_CHUNK_CHARACTERS,
) -> List[Dict[str, Any]]:
    """Merge short chunks with the previous chunk in the same section."""
    merged = []

    for chunk in chunks:
        previous = merged[-1] if merged else None
        can_merge = (
            len(chunk["text"]) < min_chars
            and previous
            and previous["metadata"].get("section") == chunk["metadata"].get("section")
            and len(previous["text"]) + len(chunk["text"]) + 2 <= max_chars
        )
        if not can_merge:
            merged.append(chunk)
            continue

        previous["text"] += "\n\n" + chunk["text"]
        previous["metadata"]["end_index"] = chunk["metadata"]["end_index"]
        previous["metadata"]["paragraphs"].extend(chunk["metadata"].get("paragraphs", []))

    return merged



def quality_gate_and_deduplicate_chunks(
    chunks: List[Dict[str, Any]],
    rejected_chunks: List[Dict[str, Any]],
    min_chars: int = MIN_CHUNK_CHARACTERS,
) -> List[Dict[str, Any]]:
    """Reject short and duplicate chunks while recording boundary warnings."""
    accepted, seen = [], set()

    for chunk in chunks:
        text = chunk["text"].strip()
        flags = []
        if re.match(r"^[a-z]", text):
            flags.append("continuation_start")
        if not re.search(r"[.!?][\"'”’)\]]?$", text):
            flags.append("incomplete_end")

        chunk["metadata"].update({"quality_flags": flags, "char_count": len(text)})
        key = (chunk.get("doi"), re.sub(r"\W+", " ", text.lower()).strip())

        if len(text) < min_chars or key in seen:
            reason = "short_text" if len(text) < min_chars else "duplicate"
            rejected_chunks.append(
                {
                    **chunk,
                    "chunk_id": f"{chunk['chunk_id']}_rejected",
                    "reject_reason": reason,
                }
            )
            continue

        chunk["text"] = text
        seen.add(key)
        accepted.append(chunk)

    return accepted


def build_table_chunks(document: Dict[str, Any], doi: str, source: str, base_metadata: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Build valid table chunks."""
    chunks = []

    for table in document.get("tables", []):
        content = str(table.get("content_text") or "").strip()
        if len(content) < MIN_TABLE_CHARACTERS or re.search(
            r"^\s*(?:received|revised|accepted|published|research article|cite this)\b",
            content,
            re.I,
        ):
            continue

        chunks.append(
            {
                "chunk_id": f"{doi}_table_{len(chunks)+1}",
                "doi": doi,
                "source": source,
                "text": content,
                "metadata": {
                    **base_metadata,
                    "context_type": "table",
                    "table_id": table.get("id"),
                    "caption": table.get("caption"),
                    "page_index": table.get("page"),
                },
            }
        )

    return chunks

def _render_page_image(pdf_path: str, page_index: int, out_dir: str, prefix: str, clip: Optional[List[float]] = None, suffix: str = "") -> str:
    """Render a PDF page or clipped region to PNG."""
    doc = fitz.open(pdf_path)
    try:
        pix = doc.load_page(page_index).get_pixmap(dpi=150, clip=fitz.Rect(clip) if clip else None)
        os.makedirs(out_dir, exist_ok=True)
        img_path = os.path.join(out_dir, f"{prefix}_{suffix or f'page{page_index+1}'}.png")
        pix.save(img_path)
        return img_path
    finally:
        doc.close()



def build_figure_chunks(document: Dict[str, Any], doi: str, source: str, pdf_path: str, base_metadata: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Build figure-caption chunks."""
    chunks = []
    has_pdf = isinstance(pdf_path, str) and pdf_path.lower().endswith(".pdf") and os.path.exists(pdf_path)

    for figure in document.get("figures", []):
        caption = filter_noise(
            figure.get("caption", ""),
            sections=document.get("sections", []),
            context_type="figure",
        )
        if len(caption) < MIN_FIGURE_CAPTION_CHARACTERS:
            continue

        page_index = figure.get("page")
        bbox = figure.get("bbox")
        figure_id = str(figure.get("id") or len(chunks) + 1)
        metadata = {
            **base_metadata,
            "context_type": "figure",
            "caption": caption,
            "figure_id": figure_id,
            "page_index": page_index,
        }
        for key in ("image_path", "image_url", "image_ref", "bbox"):
            if figure.get(key):
                metadata[key] = figure[key]

        if RENDER_FIGURE_PAGE_IMAGES and "image_path" not in metadata and has_pdf and isinstance(page_index, int):
            metadata["image_path"] = _render_page_image(
                pdf_path,
                page_index,
                os.path.join(os.path.dirname(pdf_path), "figures"),
                str(doi).replace("/", "_").replace(":", "_"),
                clip=bbox if isinstance(bbox, (list, tuple)) and len(bbox) == 4 else None,
                suffix=f"figure_{figure_id}",
            )
            metadata["image_scope"] = "figure" if bbox else "page"

        chunks.append(
            {
                "chunk_id": f"{doi}_figure_{len(chunks)+1}",
                "doi": doi,
                "source": source,
                "text": caption,
                "metadata": metadata,
            }
        )

    return chunks

def build_text_chunks(
    parsed_doc: Dict[str, Any],
    max_chars: int = MAX_CHUNK_CHARACTERS,
    chunk_overlap: int = CHUNK_OVERLAP_CHARACTERS,
    bm25_scores: Optional[Dict[str, float]] = None,
    dehyphenation_stats: Optional[Dict[str, int]] = None,
    rejected_chunks: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Build cleaned text, table and figure chunks."""
    if max_chars <= 0:
        raise ValueError("max_chars must be greater than zero.")
    if chunk_overlap < 0 or chunk_overlap >= max_chars:
        raise ValueError("chunk_overlap must be between zero and max_chars.")
    document = parsed_doc.get("document")
    if not isinstance(document, dict):
        document = parsed_doc

    doi = parsed_doc.get("doi") or document.get("doi") or parsed_doc.get("id") or document.get("path", "")
    source = parsed_doc.get("source") or parsed_doc.get("publisher") or document.get("source") or "unknown"
    pdf_path = parsed_doc.get("fulltext_path") or document.get("path", "")
    base_metadata = {
        "title": parsed_doc.get("title"),
        "journal": parsed_doc.get("journal"),
        "publisher": parsed_doc.get("publisher"),
        "year": parsed_doc.get("year"),
        "category": parsed_doc.get("category"),
        "fulltext_format": parsed_doc.get("fulltext_format") or document.get("format"),
        "source_path": pdf_path,
    }
    base_metadata = {key: value for key, value in base_metadata.items() if value not in (None, "")}
    bm25_scores = bm25_scores if bm25_scores is not None else _build_bm25_scores([parsed_doc])
    dehyphenation_stats = dehyphenation_stats if dehyphenation_stats is not None else {}
    rejected_chunks = rejected_chunks if rejected_chunks is not None else []

    text_chunks = build_section_chunks(
        document,
        str(doi),
        str(source),
        base_metadata,
        bm25_scores,
        dehyphenation_stats,
        max_chars,
        chunk_overlap,
    )
    text_chunks = merge_short_chunks(text_chunks, max_chars=max_chars)
    text_chunks = quality_gate_and_deduplicate_chunks(text_chunks, rejected_chunks)
    for index, chunk in enumerate(text_chunks, 1):
        chunk["chunk_id"] = f"{doi}_chunk_{index}"

    chunks = text_chunks
    chunks.extend(build_table_chunks(document, str(doi), str(source), base_metadata))
    chunks.extend(build_figure_chunks(document, str(doi), str(source), str(pdf_path), base_metadata))
    return chunks


def main() -> None:
    """Build RAG chunks from the configured RAG-ready records file."""
    if not RAG_READY_RECORDS_PATH.exists():
        raise FileNotFoundError(f"RAG-ready records file not found: {RAG_READY_RECORDS_PATH}")

    with RAG_READY_RECORDS_PATH.open("r", encoding="utf-8") as file:
        records = json.load(file)
    if not isinstance(records, list):
        raise ValueError("The RAG-ready records JSON must contain a list.")

    bm25_scores = _build_bm25_scores(records)
    dehyphenation_stats: Dict[str, int] = {}
    all_chunks: List[Dict[str, Any]] = []
    rejected_chunks: List[Dict[str, Any]] = []
    processed_records = 0

    for record in records:
        if not isinstance(record, dict):
            continue
        document = record.get("document")
        if not isinstance(document, dict) and not record.get("sections"):
            continue
        all_chunks.extend(
            build_text_chunks(
                record,
                bm25_scores=bm25_scores,
                dehyphenation_stats=dehyphenation_stats,
                rejected_chunks=rejected_chunks,
            )
        )
        processed_records += 1

    RAG_CHUNKS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with RAG_CHUNKS_PATH.open("w", encoding="utf-8") as file:
        json.dump({"chunks": all_chunks, "rejected_chunks": rejected_chunks}, file, ensure_ascii=False, indent=4)
        file.write("\n")

    context_counts = Counter(chunk.get("metadata", {}).get("context_type", "unknown") for chunk in all_chunks)
    print(f"Records processed  : {processed_records}")
    print(f"Chunks accepted    : {len(all_chunks)}")
    print(f"  Text             : {context_counts.get('text',0)}")
    print(f"  Tables           : {context_counts.get('table',0)}")
    print(f"  Figures          : {context_counts.get('figure',0)}")
    print(f"Chunks rejected    : {len(rejected_chunks)}")
    print(f"Dehyphenation      : joined={dehyphenation_stats.get('joined',0)}, hyphenated={dehyphenation_stats.get('hyphenated',0)}")
    print(f"Output file        : {RAG_CHUNKS_PATH}")


if __name__ == "__main__":
    main()