from __future__ import annotations

import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import json
import math
import re
import sys
from collections import Counter
from typing import Any, Dict, List

import faiss
import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer

from rag.config import (
    BLOCKED_SECTIONS,
    EMBEDDING_BATCH_SIZE,
    EMBEDDING_DEVICE,
    EMBEDDING_MODEL_NAME,
    MAX_CHUNKS_PER_DOI,
    NORMALIZE_EMBEDDINGS,
    RAG_EMBEDDING_CONFIG_PATH,
    RAG_EMBEDDINGS_PATH,
    RAG_FAISS_INDEX_PATH,
    RAG_METADATA_FILTER,
    RAG_VECTOR_METADATA_PATH,
    RERANKER_MODEL_NAME,
    RERANKER_SCORE_THRESHOLD,
    RRF_K,
)

_RERANKER = None
_EMBEDDER = None
_INDEX = None
_RECORDS = None
_EMBEDDINGS = None
_EMBEDDING_CONFIG = None
_STORE_SIGNATURE = None
_FILTERED_INDEX = None
_FILTERED_GLOBAL_INDEXES = None
_FILTER_KEY = None


# ========== RERANKING ==========

def rerank(query: str, candidates: List[Dict[str, Any]], top_k: int = 20) -> List[Dict[str, Any]]:
    """Rerank candidates, detect a local score gap and return at most 20 chunks."""
    if not candidates:
        return []

    global _RERANKER
    model_kwargs = {"device": EMBEDDING_DEVICE} if EMBEDDING_DEVICE else {}
    if _RERANKER is None:
        _RERANKER = CrossEncoder(RERANKER_MODEL_NAME, **model_kwargs)

    pairs = []
    for candidate in candidates:
        metadata = candidate.get("metadata") or {}
        parts = [
            f"Title: {metadata.get('title')}" if metadata.get("title") else "",
            f"Section: {metadata.get('section')}" if metadata.get("section") else "",
            f"Caption: {metadata.get('caption')}" if metadata.get("caption") else "",
            candidate.get("text"),
        ]
        document = "\n".join(str(value or "").strip() for value in parts if str(value or "").strip())
        pairs.append([query, document])

    scores = _RERANKER.predict(
        pairs,
        batch_size=EMBEDDING_BATCH_SIZE,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    top_k = min(max(int(top_k), 1), 20)
    ranked_indexes = []
    doi_counts = Counter()

    for candidate_index in np.argsort(-scores):
        candidate_index = int(candidate_index)
        if float(scores[candidate_index]) <= RERANKER_SCORE_THRESHOLD:
            continue

        candidate = candidates[candidate_index]
        metadata = candidate.get("metadata") or {}
        doi = str(candidate.get("doi") or metadata.get("doi") or "").strip().lower()

        if doi and doi_counts[doi] >= MAX_CHUNKS_PER_DOI:
            continue

        ranked_indexes.append(candidate_index)
        if doi:
            doi_counts[doi] += 1
        if len(ranked_indexes) >= top_k:
            break

    if not ranked_indexes:
        return []

    if len(ranked_indexes) > 2:
        ranked_scores = np.asarray([float(scores[index]) for index in ranked_indexes], dtype=np.float32)
        gaps = ranked_scores[:-1] - ranked_scores[1:]

        for gap_index, gap in enumerate(gaps):
            previous_gaps = gaps[max(0, gap_index - 3):gap_index]
            reference_gaps = previous_gaps if len(previous_gaps) >= 2 else gaps[gap_index + 1:gap_index + 4]

            if len(reference_gaps) < 2:
                continue

            baseline = float(np.median(reference_gaps))
            minimum_gap = max(0.05, float(ranked_scores[0]) * 0.15, baseline * 2.5)

            if float(gap) >= minimum_gap:
                ranked_indexes = ranked_indexes[:min(gap_index + 5, len(ranked_indexes))]
                break

    results = []
    for rank, candidate_index in enumerate(ranked_indexes, 1):
        result = dict(candidates[candidate_index])
        result["rank"] = rank
        result["rerank_score"] = float(scores[candidate_index])
        results.append(result)

    return results


# ========== METADATA FILTER ==========

def _normalize_values(value: Any) -> set[str]:
    """Normalize one scalar or collection into case-insensitive values."""
    if value in (None, ""):
        return set()
    if not isinstance(value, (list, tuple, set)):
        value = [value]
    return {
        str(item).strip().casefold()
        for item in value
        if str(item or "").strip()
    }


def _normalize_doi(value: Any) -> str:
    """Normalize a DOI for include and exclude matching."""
    doi = str(value or "").strip().lower()
    for prefix in ("https://doi.org/", "http://doi.org/", "http://dx.doi.org/", "doi:"):
        if doi.startswith(prefix):
            doi = doi[len(prefix):]
    return doi.strip()


def filter_metadata(metadata: Dict[str, Any], chunk: Dict[str, Any]) -> bool:
    """Return True when one chunk satisfies the active metadata filter."""
    for key in ("category", "journal", "publisher", "context_type", "fulltext_format"):
        allowed = _normalize_values(RAG_METADATA_FILTER.get(key))
        actual = metadata.get(key)
        if key == "publisher" and not actual:
            actual = chunk.get("source")
        if allowed and not (_normalize_values(actual) & allowed):
            return False

    allowed_sections = _normalize_values(RAG_METADATA_FILTER.get("section"))
    section = str(metadata.get("section") or "").strip().casefold()
    if allowed_sections and not any(value in section for value in allowed_sections):
        return False

    year = metadata.get("year")
    try:
        year = int(year)
    except (TypeError, ValueError):
        year = None

    year_from = RAG_METADATA_FILTER.get("year_from")
    year_to = RAG_METADATA_FILTER.get("year_to")
    if year_from is not None and (year is None or year < int(year_from)):
        return False
    if year_to is not None and (year is None or year > int(year_to)):
        return False

    doi = _normalize_doi(chunk.get("doi") or metadata.get("doi"))
    include_dois = {_normalize_doi(value) for value in RAG_METADATA_FILTER.get("include_dois", []) if _normalize_doi(value)}
    exclude_dois = {_normalize_doi(value) for value in RAG_METADATA_FILTER.get("exclude_dois", []) if _normalize_doi(value)}

    if include_dois and doi not in include_dois:
        return False
    if doi and doi in exclude_dois:
        return False

    return True


# ========== VECTOR STORE ==========

def _load_vector_store() -> tuple[Any, List[Dict[str, Any]], np.ndarray, Dict[str, Any]]:
    """Load and cache aligned FAISS, metadata, embeddings and model config."""
    global _INDEX, _RECORDS, _EMBEDDINGS, _EMBEDDING_CONFIG, _STORE_SIGNATURE
    global _FILTERED_INDEX, _FILTERED_GLOBAL_INDEXES, _FILTER_KEY

    paths = (
        RAG_FAISS_INDEX_PATH,
        RAG_EMBEDDINGS_PATH,
        RAG_VECTOR_METADATA_PATH,
        RAG_EMBEDDING_CONFIG_PATH,
    )
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(
                f"Vector-store file not found: {path}\n"
                "Run `python3 -m rag.embedding` first."
            )

    signature = tuple((str(path), path.stat().st_mtime_ns, path.stat().st_size) for path in paths)
    if signature == _STORE_SIGNATURE:
        return _INDEX, _RECORDS, _EMBEDDINGS, _EMBEDDING_CONFIG

    index = faiss.read_index(str(RAG_FAISS_INDEX_PATH))
    embeddings = np.load(RAG_EMBEDDINGS_PATH, allow_pickle=False)
    with RAG_VECTOR_METADATA_PATH.open("r", encoding="utf-8") as file:
        records = json.load(file)
    with RAG_EMBEDDING_CONFIG_PATH.open("r", encoding="utf-8") as file:
        embedding_config = json.load(file)

    if not isinstance(records, list) or not records:
        raise ValueError("vector_metadata.json must contain a non-empty list.")
    if embeddings.ndim != 2:
        raise ValueError(f"embeddings.npy must contain a 2D matrix, received {embeddings.shape}.")
    if index.ntotal != len(records) or embeddings.shape[0] != len(records):
        raise ValueError(
            f"Vector-store count mismatch: FAISS={index.ntotal}, "
            f"embeddings={embeddings.shape[0]}, metadata={len(records)}."
        )
    if index.d != embeddings.shape[1] or int(embedding_config.get("dimension", index.d)) != index.d:
        raise ValueError("Embedding dimension does not match the FAISS index.")
    if not np.isfinite(embeddings).all():
        raise ValueError("embeddings.npy contains NaN or infinite values.")

    _INDEX = index
    _RECORDS = records
    _EMBEDDINGS = np.ascontiguousarray(embeddings, dtype=np.float32)
    _EMBEDDING_CONFIG = embedding_config
    _STORE_SIGNATURE = signature
    _FILTERED_INDEX = None
    _FILTERED_GLOBAL_INDEXES = None
    _FILTER_KEY = None
    return _INDEX, _RECORDS, _EMBEDDINGS, _EMBEDDING_CONFIG


def _build_filtered_index(records: List[Dict[str, Any]], embeddings: np.ndarray) -> tuple[Any, List[int]]:
    """Build and cache a FAISS index containing only metadata-eligible vectors."""
    global _FILTERED_INDEX, _FILTERED_GLOBAL_INDEXES, _FILTER_KEY

    filter_key = (
        _STORE_SIGNATURE,
        json.dumps(RAG_METADATA_FILTER, ensure_ascii=False, sort_keys=True, default=str),
    )
    if filter_key == _FILTER_KEY:
        return _FILTERED_INDEX, _FILTERED_GLOBAL_INDEXES

    eligible_indexes = []
    for vector_index, record in enumerate(records):
        metadata = record.get("metadata") or {}
        section = re.sub(r"[^a-z0-9]+", " ", str(metadata.get("section") or "").lower()).strip()
        if any(blocked in section for blocked in BLOCKED_SECTIONS):
            continue
        if filter_metadata(metadata, record):
            eligible_indexes.append(vector_index)

    if not eligible_indexes:
        raise ValueError("No eligible chunks remain after section and metadata filtering.")

    filtered_embeddings = np.ascontiguousarray(embeddings[eligible_indexes], dtype=np.float32)
    filtered_index = faiss.IndexFlatIP(filtered_embeddings.shape[1])
    filtered_index.add(filtered_embeddings)

    _FILTERED_INDEX = filtered_index
    _FILTERED_GLOBAL_INDEXES = eligible_indexes
    _FILTER_KEY = filter_key
    return _FILTERED_INDEX, _FILTERED_GLOBAL_INDEXES


# ========== RETRIEVAL ==========

def retrieve(query: str, top_k: int = 20, candidate_k: int = 30) -> List[Dict[str, Any]]:
    """Metadata-filter chunks before dense search, BM25, RRF fusion and reranking."""
    query = str(query or "").strip()
    if not query:
        raise ValueError("Query must not be empty.")

    normalized_query = re.sub(r"\s+", " ", query.lower()).strip(" \t\r\n.!?")
    if normalized_query in {
        "hi", "hello", "hey", "thanks", "thank you", "test", "testing",
    }:
        return []

    _, records, embeddings, embedding_config = _load_vector_store()
    filtered_index, eligible_indexes = _build_filtered_index(records, embeddings)
    candidate_k = min(max(int(candidate_k), int(top_k), 1), len(eligible_indexes))

    global _EMBEDDER
    model_name = str(embedding_config.get("model_name") or EMBEDDING_MODEL_NAME)
    model_kwargs = {"device": EMBEDDING_DEVICE} if EMBEDDING_DEVICE else {}
    if _EMBEDDER is None:
        _EMBEDDER = SentenceTransformer(model_name, **model_kwargs)

    encode_query = getattr(_EMBEDDER, "encode_query", _EMBEDDER.encode)
    normalized = bool(embedding_config.get("normalized", NORMALIZE_EMBEDDINGS))
    query_vector = encode_query(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=normalized,
    )
    query_vector = np.ascontiguousarray(query_vector, dtype=np.float32)

    if query_vector.ndim != 2 or query_vector.shape[1] != filtered_index.d:
        raise ValueError(
            f"Query embedding has shape {query_vector.shape}, expected (*, {filtered_index.d})."
        )
    if normalized:
        faiss.normalize_L2(query_vector)

    dense_scores, dense_local_indexes = filtered_index.search(query_vector, candidate_k)
    dense_rank = {}
    for local_index, score in zip(dense_local_indexes[0], dense_scores[0]):
        local_index = int(local_index)
        if local_index < 0:
            continue
        vector_index = eligible_indexes[local_index]
        dense_rank[vector_index] = (len(dense_rank) + 1, float(score))

    token_pattern = re.compile(r"[A-Za-z0-9]+")
    stopwords = {
        "what", "which", "who", "when", "where", "why", "how", "is", "are", "was", "were",
        "be", "been", "being", "do", "does", "did", "the", "a", "an", "of", "in", "on", "at",
        "by", "with", "show", "some", "that", "for", "to", "and", "or",
    }
    query_terms = Counter(
        term for term in token_pattern.findall(query.lower())
        if term not in stopwords
    )
    documents = {}
    lengths = {}

    for vector_index in eligible_indexes:
        record = records[vector_index]
        metadata = record.get("metadata") or {}
        searchable_text = " ".join(
            str(value or "")
            for value in (
                metadata.get("title"),
                metadata.get("section"),
                metadata.get("caption"),
                record.get("text"),
            )
        )
        frequencies = Counter(token_pattern.findall(searchable_text.lower()))
        documents[vector_index] = frequencies
        lengths[vector_index] = sum(frequencies.values())

    document_count = len(eligible_indexes)
    average_length = sum(lengths.values()) / max(1, document_count)
    document_frequency = Counter(
        term
        for vector_index in eligible_indexes
        for term in documents[vector_index]
    )
    bm25_scores = []

    for vector_index in eligible_indexes:
        frequencies = documents[vector_index]
        length = lengths[vector_index]
        score = 0.0

        for term, query_frequency in query_terms.items():
            term_frequency = frequencies.get(term, 0)
            if not term_frequency:
                continue

            frequency = document_frequency.get(term, 0)
            inverse_document_frequency = math.log(
                1 + (document_count - frequency + 0.5) / (frequency + 0.5)
            )
            score += (
                query_frequency
                * inverse_document_frequency
                * term_frequency
                * 2.5
                / (term_frequency + 1.5 * (0.25 + 0.75 * length / max(1.0, average_length)))
            )

        if score > 0:
            bm25_scores.append((vector_index, float(score)))

    bm25_scores.sort(key=lambda item: item[1], reverse=True)
    bm25_score_map = dict(bm25_scores)
    bm25_rank = {
        vector_index: (rank, score)
        for rank, (vector_index, score) in enumerate(bm25_scores[:candidate_k], 1)
    }
    fused = {}

    for vector_index in set(dense_rank) | set(bm25_rank):
        dense_position, dense_score = dense_rank.get(vector_index, (None, 0.0))
        bm25_position, _ = bm25_rank.get(vector_index, (None, 0.0))
        bm25_score = float(bm25_score_map.get(vector_index, 0.0))
        rrf_score = (
            1.0 / (RRF_K + dense_position) if dense_position is not None else 0.0
        ) + (
            1.0 / (RRF_K + bm25_position) if bm25_position is not None else 0.0
        )
        fused[vector_index] = {
            "rrf_score": rrf_score,
            "dense_score": dense_score,
            "bm25_score": bm25_score,
            "dense_rank": dense_position,
            "bm25_rank": bm25_position,
        }

    lexical_extra = max(5, candidate_k // 2)
    candidate_indexes = list(dense_rank) + [
        vector_index
        for vector_index in bm25_rank
        if vector_index not in dense_rank
    ][:lexical_extra]
    candidate_indexes.sort(
        key=lambda vector_index: fused[vector_index]["rrf_score"],
        reverse=True,
    )
    candidates = []

    for rrf_rank, vector_index in enumerate(candidate_indexes, 1):
        record = dict(records[vector_index])
        scores = fused[vector_index]
        record.update({
            "rank": rrf_rank,
            "rrf_rank": rrf_rank,
            "rrf_score": scores["rrf_score"],
            "dense_score": scores["dense_score"],
            "bm25_score": scores["bm25_score"],
            "dense_rank": scores["dense_rank"],
            "bm25_rank": scores["bm25_rank"],
        })
        candidates.append(record)

    return rerank(query, candidates, top_k)


def main() -> None:
    """Run retrieval from a command-line query and print ranked chunks."""
    query = " ".join(sys.argv[1:]).strip() or input("Query: ").strip()
    results = retrieve(query)

    if not results:
        print("\nNo relevant results found.")
        return

    print(f"\nRetrieved results : {len(results)}")
    print("=" * 72)

    for result in results:
        metadata = result.get("metadata") or {}
        doi = result.get("doi") or metadata.get("doi") or "Unknown"
        print(
            f"\n[{result['rank']}] "
            f"Rerank={result['rerank_score']:.4f} | "
            f"RRF={result['rrf_score']:.5f} | "
            f"Dense={result['dense_score']:.4f} | "
            f"BM25={result['bm25_score']:.4f}"
        )
        print(f"Title   : {metadata.get('title') or 'Unknown'}")
        print(
            f"Section : "
            f"{metadata.get('section') or metadata.get('context_type') or 'Unknown'}"
        )
        print(f"DOI     : {doi}")
        print("-" * 72)
        print(str(result.get("text") or "").strip())


if __name__ == "__main__":
    main()