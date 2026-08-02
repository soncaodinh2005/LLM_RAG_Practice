'''
```text
LLM_RAG/
│
├── .cache/
│   └── pycache/
│
├── data/
│   ├── literature_mining/
│   │   ├── raw/
│   │   │   ├── acs/
│   │   │   ├── assets/
│   │   │   ├── elsevier/
│   │   │   ├── rsc/
│   │   │   └── wiley/
│   │   ├── classified_records.json
│   │   ├── full_records.json
│   │   ├── openalex_records.json
│   │   └── whitelist_journals.csv
│   │
│   └── rag/
│       ├── chunks.json
│       ├── rag_ready_records.json
│       └── vector_store/
│           ├── faiss.index
│           ├── embeddings.npy
│           ├── vector_metadata.json
│           └── embedding_config.json
│
├── literature_mining/
│   ├── __init__.py
│   ├── config.py
│   ├── api_openalex.py
│   ├── corpus_builder.py
│   ├── parsers.py
│   ├── publisher_tdm.py
│   ├── pipeline.py
│   └── utils.py
│
├── rag/
│   ├── __init__.py
│   ├── config.py
│   ├── filter.py
│   ├── chunking.py
│   ├── embedding.py
│   ├── retrieval.py
│   ├── llm_ans_gen.py
│   └── pipeline.py
│
├── .env
├── project_config.py
├── pipeline.py
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

'''

from pathlib import Path

from dotenv import load_dotenv

# ========== PROJECT ROOT ==========
PROJECT_ROOT=Path(__file__).resolve().parent
DATA_DIR=PROJECT_ROOT/"data"
LITERATURE_DATA_DIR=DATA_DIR/"literature_mining"
RAG_DATA_DIR=DATA_DIR/"rag"
VECTOR_STORE_DIR=RAG_DATA_DIR/"vector_store"
OUTPUT_DATA_DIR=DATA_DIR/"output"
ENV_PATH=PROJECT_ROOT/".env"
TERMINAL_LOG_PATH=OUTPUT_DATA_DIR/"terminal.out"

load_dotenv(ENV_PATH)

# ========== CREATE DATA DIRECTORIES ==========
for path in (DATA_DIR,LITERATURE_DATA_DIR,RAG_DATA_DIR,VECTOR_STORE_DIR,OUTPUT_DATA_DIR):
    path.mkdir(parents=True,exist_ok=True)