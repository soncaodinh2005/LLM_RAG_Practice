from __future__ import annotations

import os
import re

from dotenv import load_dotenv

from project_config import (
    ENV_PATH,
    LITERATURE_DATA_DIR,
    RAG_DATA_DIR,
    TERMINAL_LOG_PATH,
    VECTOR_STORE_DIR,
)

load_dotenv(ENV_PATH)

# ========== DATA PATHS ==========

FULL_RECORDS_PATH = LITERATURE_DATA_DIR / "full_records.json"
RAG_READY_RECORDS_PATH = RAG_DATA_DIR / "rag_ready_records.json"
RAG_CHUNKS_PATH = RAG_DATA_DIR / "chunks.json"
RAG_FAISS_INDEX_PATH = VECTOR_STORE_DIR / "faiss.index"
RAG_EMBEDDINGS_PATH = VECTOR_STORE_DIR / "embeddings.npy"
RAG_VECTOR_METADATA_PATH = VECTOR_STORE_DIR / "vector_metadata.json"
RAG_EMBEDDING_CONFIG_PATH = VECTOR_STORE_DIR / "embedding_config.json"

# ========== RAG FILTERING ==========

MIN_TEXT_CHARACTERS = max(1, int(os.getenv("MIN_TEXT_CHARACTERS", "1000")))

# ========== CHUNKING ==========

MIN_CHUNK_CHARACTERS = max(1, int(os.getenv("MIN_CHUNK_CHARACTERS", "250")))
MAX_CHUNK_CHARACTERS = max(
    MIN_CHUNK_CHARACTERS,
    int(os.getenv("MAX_CHUNK_CHARACTERS", "1500")),
)
CHUNK_OVERLAP_CHARACTERS = max(
    0,
    min(
        int(os.getenv("CHUNK_OVERLAP_CHARACTERS", "150")),
        MAX_CHUNK_CHARACTERS - 1,
    ),
)
MIN_TABLE_CHARACTERS = max(1, int(os.getenv("MIN_TABLE_CHARACTERS", "80")))
MIN_FIGURE_CAPTION_CHARACTERS = max(
    1,
    int(os.getenv("MIN_FIGURE_CAPTION_CHARACTERS", "60")),
)
RENDER_FIGURE_PAGE_IMAGES = (
    os.getenv("RENDER_FIGURE_PAGE_IMAGES", "true").strip().lower() == "true"
)
TEXT_CHUNK_SEPARATORS = ["\n\n", "\n", ". ", "; ", " ", ""]

# ========== EMBEDDING ==========

EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "BAAI/bge-m3").strip()
EMBEDDING_DEVICE = os.getenv("EMBEDDING_DEVICE", "").strip() or None
EMBEDDING_BATCH_SIZE = 2
EMBEDDING_MAX_SEQ_LENGTH = 1024
NORMALIZE_EMBEDDINGS = (
    os.getenv("NORMALIZE_EMBEDDINGS", "true").strip().lower() == "true"
)

# ========== RETRIEVAL AND RERANKING ==========

RERANKER_MODEL_NAME = os.getenv(
    "RERANKER_MODEL_NAME",
    "BAAI/bge-reranker-v2-m3",
).strip()
RERANKER_SCORE_THRESHOLD = float(
    os.getenv("RERANKER_SCORE_THRESHOLD", "0.05")
)
MAX_CHUNKS_PER_DOI = max(1, int(os.getenv("MAX_CHUNKS_PER_DOI", "2")))
RRF_K = max(1, int(os.getenv("RRF_K", "60")))

# ========== METADATA FILTER ==========

RAG_METADATA_FILTER = {
    "category": [],
    "year_from": None,
    "year_to": None,
    "journal": [],
    "publisher": [],
    "context_type": [],
    "fulltext_format": [],
    "section": [],
    "include_dois": [],
    "exclude_dois": [],
}

# ========== LLM PROVIDER DEFAULTS ==========

DEEPSEEK_DEFAULT_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_DEFAULT_MODEL = "deepseek-chat"
OPENAI_DEFAULT_BASE_URL = "https://api.openai.com/v1"
OPENAI_DEFAULT_MODEL = ""
SILICONFLOW_DEFAULT_BASE_URL = "https://api.siliconflow.cn/v1"
SILICONFLOW_DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct"

LLM_PROVIDER_ORDER = ("deepseek", "openai", "siliconflow", "custom")
LLM_PROVIDER_PRESETS = {
    "deepseek": {
        "label": "DeepSeek",
        "api_key_env": "DEEPSEEK_API_KEY",
        "base_url_env": "DEEPSEEK_BASE_URL",
        "model_env": "DEEPSEEK_MODEL",
        "default_base_url": DEEPSEEK_DEFAULT_BASE_URL,
        "default_model": DEEPSEEK_DEFAULT_MODEL,
    },
    "openai": {
        "label": "OpenAI",
        "api_key_env": "OPENAI_API_KEY",
        "base_url_env": "OPENAI_BASE_URL",
        "model_env": "OPENAI_MODEL",
        "default_base_url": OPENAI_DEFAULT_BASE_URL,
        "default_model": OPENAI_DEFAULT_MODEL,
    },
    "siliconflow": {
        "label": "SiliconFlow",
        "api_key_env": "SILICONFLOW_API_KEY",
        "base_url_env": "SILICONFLOW_BASE_URL",
        "model_env": "SILICONFLOW_MODEL",
        "default_base_url": SILICONFLOW_DEFAULT_BASE_URL,
        "default_model": SILICONFLOW_DEFAULT_MODEL,
    },
    "custom": {
        "label": "Custom OpenAI-compatible API",
        "api_key_env": "",
        "base_url_env": "",
        "model_env": "",
        "default_base_url": "",
        "default_model": "",
    },
}

# ========== LLM GENERATION ==========

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "").strip()
DEEPSEEK_BASE_URL = os.getenv(
    "DEEPSEEK_BASE_URL",
    DEEPSEEK_DEFAULT_BASE_URL,
).strip()
DEEPSEEK_MODEL = os.getenv(
    "DEEPSEEK_MODEL",
    DEEPSEEK_DEFAULT_MODEL,
).strip()
DEEPSEEK_THINKING = os.getenv("DEEPSEEK_THINKING", "").strip()
LLM_TEMPERATURE = float(
    os.getenv(
        "LLM_TEMPERATURE",
        os.getenv("DEEPSEEK_TEMPERATURE", "0.1"),
    )
)
LLM_MAX_TOKENS = max(
    1,
    int(
        os.getenv(
            "LLM_MAX_TOKENS",
            os.getenv("DEEPSEEK_MAX_TOKENS", "1600"),
        )
    ),
)
LLM_TOP_K = max(1, int(os.getenv("LLM_TOP_K", "8")))
LLM_CONTEXT_CHARACTERS = max(
    1000,
    int(os.getenv("LLM_CONTEXT_CHARACTERS", "9000")),
)
MAX_CITATIONS_PER_SENTENCE = 2
NO_RELEVANT_EVIDENCE_ANSWER = (
    "No relevant evidence was found in the indexed corpus."
)

# ========== LLM PROMPTS ==========

ANSWER_SYSTEM_PROMPT = """You are a scientific literature RAG assistant specialised in excited-state intramolecular proton transfer (ESIPT), photophysics, fluorescent materials, spectroscopy, theoretical calculations and related optoelectronic applications.

Answer the user's question using ONLY the numbered context passages provided. Do not use external knowledge, memory or unsupported assumptions.

Evidence rules:
- Support every factual claim directly with the context.
- Cite claims using source numbers such as [1] or [2][3].
- Use the single strongest source when it is sufficient.
- Use at most two citations in one sentence.
- Do not cite irrelevant passages or produce long citation chains.
- Do not infer missing values, compound identities, mechanisms, conditions or conclusions.
- If the context is insufficient, conflicting or indirect, state this explicitly instead of guessing.

Answer rules:
- Answer directly, concisely and scientifically.
- Preserve compound names, numerical values, units and experimental conditions exactly as reported.
- Answer in the same language as the user's question.
- Do not add a separate reference list.
- Return plain text only.
- Do not use Markdown, LaTeX, MathJax or HTML.
- Do not use formatting markers such as **, __, *, _, ~~, backticks, headings, tables or code fences.
- Do not use subscript or superscript syntax such as sub{}, sup{}, _{}, ^{}, <sub> or <sup>.
- Do not use Unicode subscript or superscript characters.
- Write scientific notation in readable plain text, for example H2O, CO2, S1, lambda_em, cm^-1 and 10^-6.
- Use short paragraphs. Use simple hyphen bullets only when they improve clarity.
- Do not use decorative symbols or emojis."""

ANSWER_USER_PROMPT = """NUMBERED CONTEXT PASSAGES:
{context}

QUESTION:
{question}

Answer using only the numbered context above. Cite each factual claim as [n] or [n][m]. If the evidence is insufficient, say so explicitly. Return concise plain text without Markdown, LaTeX, HTML or special formatting."""

# ========== TEXT CLEANING ==========

BLOCKED_SECTIONS = (
    "references",
    "bibliography",
    "acknowledgement",
    "acknowledgements",
    "acknowledgment",
    "acknowledgments",
    "author information",
    "associated content",
)
PUBLICATION_LABELS = {
    "article",
    "research article",
    "communication",
    "letter",
    "review",
    "full paper",
    "paper",
    "editorial",
    "perspective",
    "viewpoint",
    "feature article",
    "supporting information",
    "graphical abstract",
    "abstract",
    "keywords",
    "toc graphic",
}
NOISE_LINE_PATTERN = re.compile(
    r"(?:downloaded from|view article online|read online|supporting information|"
    r"article recommendations|citation metrics|permissions and reprints|"
    r"terms and conditions|creative commons|all rights reserved|copyright|©|"
    r"doi:\s*10\.|https?://|www\.)",
    re.I,
)
AFFILIATION_PATTERN = re.compile(
    r"(?:department|university|institute|college|school|laboratory|centre|center|"
    r"academy|faculty|hospital|corresponding author|present address|postal code|"
    r"china|usa|united states|india|japan|korea|germany|france|italy|spain|"
    r"singapore|hong kong)",
    re.I,
)
SCIENTIFIC_PATTERN = re.compile(
    r"(?:\b(?:esipt|fluorescen|photoluminescen|absorp|emission|excited[- ]state|"
    r"proton transfer|tautomer|spectrum|spectra|quantum yield|lifetime|dft|tddft|"
    r"molecular|compound|solvent|nm|ev|cm[-−]?1|fig(?:ure)?\.?\s*\d|table\s*\d)\b|"
    r"[A-Za-z]+\d+[A-Za-z0-9]*|[A-Z][a-z]?[-–—][A-Z][a-z]?)",
    re.I,
)