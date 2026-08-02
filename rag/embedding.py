from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from rag.config import (
    EMBEDDING_BATCH_SIZE,
    EMBEDDING_DEVICE,
    EMBEDDING_MAX_SEQ_LENGTH,
    EMBEDDING_MODEL_NAME,
    NORMALIZE_EMBEDDINGS,
    RAG_CHUNKS_PATH,
    RAG_EMBEDDING_CONFIG_PATH,
    RAG_EMBEDDINGS_PATH,
    RAG_FAISS_INDEX_PATH,
    RAG_VECTOR_METADATA_PATH,
)


def _build_embedding_text(chunk: Dict[str, Any]) -> str:
    """Build the semantic text sent to the embedding model."""
    text = str(chunk.get("text") or "").strip()
    metadata = chunk.get("metadata") or {}
    title = str(metadata.get("title") or "").strip()
    section = str(metadata.get("section") or "").strip()
    context_type = str(metadata.get("context_type") or "text").strip().lower()
    caption = str(metadata.get("caption") or "").strip()

    parts: List[str] = []
    if title:
        parts.append(f"Title: {title}")
    if section and section.lower() not in {"fulltext", "body", "section"}:
        parts.append(f"Section: {section}")

    if context_type == "table":
        if caption and caption.lower() not in text.lower():
            parts.append(f"Table caption: {caption}")
        parts.append(f"Table content:\n{text}")
    elif context_type == "figure":
        parts.append(f"Figure caption:\n{text}")
    else:
        parts.append(f"Passage:\n{text}")

    return "\n\n".join(parts).strip()


def build_vector_store(
    chunks: List[Dict[str, Any]],
) -> Tuple[faiss.Index, np.ndarray, List[Dict[str, Any]], Dict[str, Any]]:
    """Encode valid chunks and build an exact cosine-similarity FAISS index."""
    valid_chunks: List[Dict[str, Any]] = []
    embedding_texts: List[str] = []

    for chunk in chunks:
        if not isinstance(chunk, dict):
            continue

        chunk_id = str(chunk.get("chunk_id") or "").strip()
        text = str(chunk.get("text") or "").strip()
        embedding_text = _build_embedding_text(chunk)

        if chunk_id and text and embedding_text:
            valid_chunks.append(chunk)
            embedding_texts.append(embedding_text)

    if not valid_chunks:
        raise ValueError("No valid chunks were found for embedding.")

    model_kwargs = {"device": EMBEDDING_DEVICE} if EMBEDDING_DEVICE else {}
    print(f"Embedding model    : {EMBEDDING_MODEL_NAME}")
    model = SentenceTransformer(EMBEDDING_MODEL_NAME, **model_kwargs)
    model.max_seq_length=EMBEDDING_MAX_SEQ_LENGTH

    encode_document = getattr(model, "encode_document", model.encode)
    embeddings = encode_document(
        embedding_texts,
        batch_size=EMBEDDING_BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=NORMALIZE_EMBEDDINGS,
    )
    embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)

    if embeddings.ndim != 2:
        raise ValueError(f"Expected a 2D embedding matrix, received {embeddings.shape}.")
    if embeddings.shape[0] != len(valid_chunks):
        raise ValueError("Embedding count does not match valid chunk count.")
    if not np.isfinite(embeddings).all():
        raise ValueError("The embedding matrix contains NaN or infinite values.")

    if NORMALIZE_EMBEDDINGS:
        faiss.normalize_L2(embeddings)

    dimension = int(embeddings.shape[1])
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    if index.ntotal != len(valid_chunks):
        raise RuntimeError(
            f"FAISS contains {index.ntotal} vectors, expected {len(valid_chunks)}."
        )

    vector_metadata = [
        {
            "vector_index": vector_index,
            "chunk_id": chunk["chunk_id"],
            "doi": chunk.get("doi"),
            "source": chunk.get("source"),
            "text": chunk["text"],
            "metadata": dict(chunk.get("metadata") or {}),
            "embedding_text_sha256": hashlib.sha256(
                embedding_text.encode("utf-8")
            ).hexdigest(),
        }
        for vector_index, (chunk, embedding_text) in enumerate(
            zip(valid_chunks, embedding_texts)
        )
    ]

    embedding_config = {
        "model_name": EMBEDDING_MODEL_NAME,
        "dimension": dimension,
        "chunk_count": len(valid_chunks),
        "normalized": NORMALIZE_EMBEDDINGS,
        "similarity": "cosine_via_inner_product",
        "faiss_index_type": "IndexFlatIP",
        "batch_size": EMBEDDING_BATCH_SIZE,
        "device": EMBEDDING_DEVICE or str(model.device),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "chunks_sha256": hashlib.sha256(RAG_CHUNKS_PATH.read_bytes()).hexdigest(),
    }

    return index, embeddings, vector_metadata, embedding_config


def main() -> None:
    """Read chunks.json, generate embeddings and save the FAISS vector store."""
    if not RAG_CHUNKS_PATH.exists():
        raise FileNotFoundError(
            f"Chunk file not found: {RAG_CHUNKS_PATH}\n"
            "Run `python3 -m rag.chunking` first."
        )

    print(f"Input file         : {RAG_CHUNKS_PATH}")
    with RAG_CHUNKS_PATH.open("r", encoding="utf-8") as file:
        payload = json.load(file)

    if isinstance(payload, list):
        chunks = payload
    elif isinstance(payload, dict):
        chunks = next(
            (
                payload[key]
                for key in (
                    "chunks",
                    "accepted_chunks",
                    "accepted",
                    "data",
                    "records",
                    "items",
                )
                if isinstance(payload.get(key), list)
            ),
            None,
        )

        if chunks is None and {"chunk_id", "text"}.issubset(payload):
            chunks = [payload]

        if chunks is None:
            list_fields = [
                value for value in payload.values() if isinstance(value, list)
            ]
            chunks = list_fields[0] if len(list_fields) == 1 else None

        if chunks is None:
            raise ValueError(
                "Could not locate a chunk list in chunks.json. "
                f"Top-level keys: {list(payload)}"
            )
    else:
        raise ValueError(
            "chunks.json must contain a list or an object containing a chunk list."
        )

    print(f"Chunks loaded      : {len(chunks)}")
    index, embeddings, vector_metadata, embedding_config = build_vector_store(chunks)

    for path in (
        RAG_FAISS_INDEX_PATH,
        RAG_EMBEDDINGS_PATH,
        RAG_VECTOR_METADATA_PATH,
        RAG_EMBEDDING_CONFIG_PATH,
    ):
        path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = RAG_FAISS_INDEX_PATH.with_suffix(
        RAG_FAISS_INDEX_PATH.suffix + ".tmp"
    )
    faiss.write_index(index, str(temporary_path))
    temporary_path.replace(RAG_FAISS_INDEX_PATH)

    temporary_path = RAG_EMBEDDINGS_PATH.with_suffix(
        RAG_EMBEDDINGS_PATH.suffix + ".tmp"
    )
    with temporary_path.open("wb") as file:
        np.save(file, embeddings)
    temporary_path.replace(RAG_EMBEDDINGS_PATH)

    for path, data in (
        (RAG_VECTOR_METADATA_PATH, vector_metadata),
        (RAG_EMBEDDING_CONFIG_PATH, embedding_config),
    ):
        temporary_path = path.with_suffix(path.suffix + ".tmp")
        with temporary_path.open("w", encoding="utf-8") as file:
            json.dump(data, file, ensure_ascii=False, indent=4)
            file.write("\n")
        temporary_path.replace(path)

    print(f"Chunks embedded    : {len(vector_metadata)}")
    print(f"Vector dimension   : {embeddings.shape[1]}")
    print(f"FAISS vectors      : {index.ntotal}")
    print(f"FAISS index        : {RAG_FAISS_INDEX_PATH}")
    print(f"Embeddings         : {RAG_EMBEDDINGS_PATH}")
    print(f"Vector metadata    : {RAG_VECTOR_METADATA_PATH}")
    print(f"Embedding config   : {RAG_EMBEDDING_CONFIG_PATH}")


if __name__ == "__main__":
    main()