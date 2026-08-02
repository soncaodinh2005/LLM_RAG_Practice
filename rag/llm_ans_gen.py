from __future__ import annotations

import json
import logging
import os
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

from dotenv import load_dotenv
from openai import OpenAI

from project_config import OUTPUT_DATA_DIR
from rag.config import (
    ANSWER_SYSTEM_PROMPT,
    ANSWER_USER_PROMPT,
    DEEPSEEK_THINKING,
    ENV_PATH,
    LLM_MAX_TOKENS,
    LLM_PROVIDER_ORDER,
    LLM_PROVIDER_PRESETS,
    LLM_TEMPERATURE,
    NO_RELEVANT_EVIDENCE_ANSWER,
)
from rag.retrieval import retrieve

logger = logging.getLogger(__name__)

_ACTIVE_LLM_CONFIG: Optional["LLMConfig"] = None
_LLM_CLIENT: Optional[OpenAI] = None


@dataclass(frozen=True)
class LLMConfig:
    """Resolved configuration for one OpenAI-compatible LLM endpoint."""

    provider: str
    api_key: str = field(repr=False)
    base_url: str
    model: str


def _first_nonempty(*values: Optional[str]) -> str:
    """Return the first non-empty stripped string."""
    for value in values:
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


def _resolve_llm_config(provider: str) -> LLMConfig:
    """Resolve one selected provider from the latest environment values."""
    load_dotenv(ENV_PATH, override=True)
    provider = str(provider or "").strip().lower()

    if provider not in LLM_PROVIDER_PRESETS:
        supported = ", ".join(LLM_PROVIDER_ORDER)
        raise ValueError(f"Unsupported LLM provider '{provider}'. Supported providers: {supported}.")

    preset = LLM_PROVIDER_PRESETS[provider]
    api_key_env = preset["api_key_env"]
    base_url_env = preset["base_url_env"]
    model_env = preset["model_env"]

    api_key = _first_nonempty(os.getenv("LLM_API_KEY"), os.getenv(api_key_env) if api_key_env else None)
    base_url = _first_nonempty(
        os.getenv("LLM_BASE_URL"),
        os.getenv(base_url_env) if base_url_env else None,
        preset["default_base_url"],
    )
    model = _first_nonempty(
        os.getenv("LLM_MODEL"),
        os.getenv(model_env) if model_env else None,
        preset["default_model"],
    )

    label = preset["label"]
    if not api_key:
        expected = f"LLM_API_KEY or {api_key_env}" if api_key_env else "LLM_API_KEY"
        raise ValueError(f"API key for {label} was not found in {ENV_PATH}. Set {expected}.")
    if not base_url:
        expected = f"LLM_BASE_URL or {base_url_env}" if base_url_env else "LLM_BASE_URL"
        raise ValueError(f"Base URL for {label} was not found. Set {expected}.")
    if not model:
        expected = f"LLM_MODEL or {model_env}" if model_env else "LLM_MODEL"
        raise ValueError(f"Model for {label} was not found. Set {expected}.")

    parsed_url = urlparse(base_url)
    if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
        raise ValueError(f"Base URL for {label} is invalid. Use an absolute http:// or https:// URL.")

    return LLMConfig(provider=provider, api_key=api_key, base_url=base_url.rstrip("/"), model=model)


def configure_llm_provider() -> bool:
    """Choose and initialise one available OpenAI-compatible LLM provider."""
    global _ACTIVE_LLM_CONFIG, _LLM_CLIENT

    while True:
        print("Choose LLM API")
        print("  0. Cancel")
        for index, provider in enumerate(LLM_PROVIDER_ORDER, 1):
            print(f"  {index}. {LLM_PROVIDER_PRESETS[provider]['label']}")

        raw = input("Choose number [1]: ").strip() or "1"
        if raw == "0":
            return False

        try:
            index = int(raw)
            if not 1 <= index <= len(LLM_PROVIDER_ORDER):
                raise ValueError
            provider = LLM_PROVIDER_ORDER[index - 1]
        except ValueError:
            print("[FAILED] Invalid choice. Please choose again.\n")
            continue

        try:
            config = _resolve_llm_config(provider)
        except ValueError as exc:
            print(f"[FAILED] {exc}")
            print(f"Please choose another LLM API or update the API key in {ENV_PATH}.")
            input("Press Enter to reload .env and choose again: ")
            load_dotenv(ENV_PATH, override=True)
            print(f"Environment reloaded : {ENV_PATH}\n")
            continue

        _ACTIVE_LLM_CONFIG = config
        _LLM_CLIENT = OpenAI(api_key=config.api_key, base_url=config.base_url)
        print(f"LLM provider        : {LLM_PROVIDER_PRESETS[provider]['label']}")
        print(f"LLM model           : {config.model}")
        print(f"LLM base URL        : {config.base_url}")
        return True


def get_active_llm_config() -> Optional[LLMConfig]:
    """Return the active provider configuration without exposing its API key."""
    return _ACTIVE_LLM_CONFIG


def _ensure_llm_provider() -> tuple[LLMConfig, OpenAI]:
    """Return the active provider, prompting for one when necessary."""
    if _ACTIVE_LLM_CONFIG is None or _LLM_CLIENT is None:
        if not configure_llm_provider():
            raise RuntimeError("No LLM API was selected.")
    return _ACTIVE_LLM_CONFIG, _LLM_CLIENT


def _safe_model_dump(value: Any) -> Any:
    """Convert OpenAI SDK response objects into JSON-compatible structures."""
    try:
        if hasattr(value, "model_dump"):
            return value.model_dump()
    except Exception:
        pass
    return value


def _extract_text_from_choice(choice: Any) -> str:
    """Extract final text from common OpenAI-compatible response shapes."""
    message = getattr(choice, "message", None)
    content = getattr(message, "content", None) if message is not None else None

    if isinstance(content, str) and content.strip():
        return content.strip()

    if isinstance(content, list):
        parts = [
            item["text"].strip()
            for item in content
            if isinstance(item, dict) and isinstance(item.get("text"), str) and item["text"].strip()
        ]
        if parts:
            return "\n".join(parts)

    choice_dump = _safe_model_dump(choice)
    if isinstance(choice_dump, dict):
        message_dump = choice_dump.get("message") or {}

        if isinstance(message_dump, dict):
            for key in ("content", "text", "output_text"):
                value = message_dump.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()
                if isinstance(value, list):
                    parts = [
                        item["text"].strip()
                        for item in value
                        if isinstance(item, dict)
                        and isinstance(item.get("text"), str)
                        and item["text"].strip()
                    ]
                    if parts:
                        return "\n".join(parts)

            reasoning = message_dump.get("reasoning_content")
            if isinstance(reasoning, str) and reasoning.strip():
                logger.warning(
                    "LLM response contained reasoning_content but no final content. finish_reason=%s",
                    getattr(choice, "finish_reason", None),
                )

        for key in ("text", "output_text"):
            value = choice_dump.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()

    logger.warning(
        "LLM response contained no usable final content. finish_reason=%s",
        getattr(choice, "finish_reason", None),
    )
    return ""


def _build_context(results: List[Dict[str, Any]]) -> tuple[str, List[Dict[str, Any]]]:
    """Build numbered context and aligned source metadata."""
    context_blocks = []
    sources = []

    for source_number, result in enumerate(results, 1):
        metadata = result.get("metadata") or {}
        title = str(metadata.get("title") or "Unknown title").strip()
        section = str(metadata.get("section") or metadata.get("context_type") or "Unknown section").strip()
        doi = str(result.get("doi") or "Unknown DOI").strip()
        text = str(result.get("text") or "").strip()

        context_blocks.append(
            f"[{source_number}]\nTitle: {title}\nSection: {section}\nDOI: {doi}\nContent: {text}"
        )
        sources.append(
            {
                "source_number": source_number,
                "chunk_id": result.get("chunk_id"),
                "title": title,
                "section": section,
                "doi": doi,
                "rrf_score": result.get("rrf_score"),
                "dense_score": result.get("dense_score"),
                "bm25_score": result.get("bm25_score"),
                "rerank_score": result.get("rerank_score"),
            }
        )

    return "\n\n".join(context_blocks), sources


def _build_extra_body(config: LLMConfig) -> Optional[Dict[str, Any]]:
    """Return provider-specific text-generation options."""
    if config.provider != "deepseek":
        return None

    thinking = _first_nonempty(DEEPSEEK_THINKING, os.getenv("DEEPSEEK_THINKING"), "disabled")
    return {"thinking": {"type": thinking}}


def _save_answer_json(result: Dict[str, Any]) -> Path:
    """Append one complete RAG answer to a shared atomic JSON file."""
    OUTPUT_DATA_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DATA_DIR / "rag_answers.json"
    result["output_file"] = str(output_path)

    answers = []
    if output_path.exists():
        try:
            with output_path.open("r", encoding="utf-8") as file:
                existing = json.load(file)
            if isinstance(existing, list):
                answers = existing
        except (OSError, json.JSONDecodeError):
            logger.warning("Could not read the existing answer file. A new file will be created.")

    answers.append(result)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(answers, file, ensure_ascii=False, indent=4, default=str)
        file.write("\n")
    temporary_path.replace(output_path)
    return output_path


def answer_query(query: str, top_k: int = 8) -> Dict[str, Any]:
    """Retrieve evidence, call the selected LLM and save the grounded answer."""
    query = str(query or "").strip()
    if not query:
        raise ValueError("Query must not be empty.")

    config, client = _ensure_llm_provider()
    started_at = time.perf_counter()
    created_at = datetime.now(timezone.utc).isoformat()
    results = retrieve(query, top_k=top_k)

    if not results:
        result = {
            "query": query,
            "provider": config.provider,
            "model": config.model,
            "answer": NO_RELEVANT_EVIDENCE_ANSWER,
            "sources": [],
            "usage": None,
            "elapsed_seconds": round(time.perf_counter() - started_at, 3),
            "created_at_utc": created_at,
        }
        _save_answer_json(result)
        return result

    context, sources = _build_context(results)
    request: Dict[str, Any] = {
        "model": config.model,
        "messages": [
            {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
            {"role": "user", "content": ANSWER_USER_PROMPT.format(context=context, question=query)},
        ],
        "temperature": LLM_TEMPERATURE,
        "max_tokens": LLM_MAX_TOKENS,
        "stream": False,
    }

    extra_body = _build_extra_body(config)
    if extra_body is not None:
        request["extra_body"] = extra_body

    response = client.chat.completions.create(**request)
    answer = _extract_text_from_choice(response.choices[0])
    if not answer:
        raise RuntimeError(f"{LLM_PROVIDER_PRESETS[config.provider]['label']} returned an empty answer.")

    result = {
        "query": query,
        "provider": config.provider,
        "model": config.model,
        "answer": answer,
        "sources": sources,
        "usage": _safe_model_dump(response.usage) if response.usage else None,
        "elapsed_seconds": round(time.perf_counter() - started_at, 3),
        "created_at_utc": created_at,
    }
    _save_answer_json(result)
    return result


def main() -> None:
    """Run retrieval-augmented question answering from the command line."""
    if not configure_llm_provider():
        print("[FAILED] No LLM API was selected.")
        return

    query = " ".join(sys.argv[1:]).strip() or input("Question: ").strip()
    result = answer_query(query)

    print("\nANSWER")
    print("=" * 72)
    print(result["answer"])

    print("\nSOURCES")
    print("=" * 72)
    for source in result["sources"]:
        print(
            f"[{source['source_number']}] {source['title']}\n"
            f"    Section : {source['section']}\n"
            f"    DOI     : {source['doi']}"
        )

    print("\nOUTPUT")
    print("=" * 72)
    print(result["output_file"])


if __name__ == "__main__":
    main()