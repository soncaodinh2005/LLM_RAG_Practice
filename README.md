ESIPT Literature Mining and RAG

An end-to-end pipeline that collects scientific literature on excited-state intramolecular proton transfer (ESIPT) and answers questions using evidence retrieved from the indexed corpus.

Literature Mining: OpenAlex → classification → download → PDF/XML parsing
RAG: filtering → chunking → embedding → retrieval → reranking → LLM answer

Project Structure

LLM_RAG/
├── .cache/
│   └── pycache/
├── data/
│   ├── literature_mining/
│   │   ├── raw/
│   │   │   ├── assets/
│   │   │   ├── elsevier/
│   │   │   ├── wiley/
│   │   │   ├── springer/
│   │   │   ├── mdpi/
│   │   │   ├── hindawi/
│   │   │   ├── rsc/
│   │   │   ├── acs/
│   │   │   ├── aaas/
│   │   │   ├── pnas/
│   │   │   └── other/
│   │   ├── whitelist_journals.csv
│   │   ├── openalex_records.json
│   │   ├── classified_records.json
│   │   └── full_records.json
│   ├── rag/
│   │   ├── rag_ready_records.json
│   │   ├── chunks.json
│   │   └── vector_store/
│   │       ├── faiss.index
│   │       ├── embeddings.npy
│   │       ├── vector_metadata.json
│   │       └── embedding_config.json
│   └── output/
│       ├── terminal.out
│       └── rag_answers.json
├── literature_mining/
│   ├── config.py
│   ├── api_openalex.py
│   ├── corpus_builder.py
│   ├── publisher_tdm.py
│   ├── parsers.py
│   ├── pipeline.py
│   └── utils.py
├── rag/
│   ├── config.py
│   ├── filter.py
│   ├── chunking.py
│   ├── embedding.py
│   ├── retrieval.py
│   ├── llm_ans_gen.py
│   └── pipeline.py
├── .env
├── project_config.py
├── pipeline.py
├── requirements.txt
└── README.md

Data directories are created automatically. Publisher folders are created when files are downloaded.

Installation

git clone <repository-url>
cd LLM_RAG

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

Environment Variables

Create .env in the project root:

# Literature discovery and download
OPENALEX_API_KEY=
ELSEVIER_API_KEY=
WILEY_TDM_TOKEN=

# DeepSeek
DEEPSEEK_API_KEY=
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-chat

# OpenAI
OPENAI_API_KEY=
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_MODEL=

# SiliconFlow
SILICONFLOW_API_KEY=
SILICONFLOW_BASE_URL=https://api.siliconflow.cn/v1
SILICONFLOW_MODEL=Qwen/Qwen2.5-7B-Instruct

# Optional RAG settings
EMBEDDING_MODEL_NAME=BAAI/bge-m3
EMBEDDING_DEVICE=
NORMALIZE_EMBEDDINGS=true
RERANKER_MODEL_NAME=BAAI/bge-reranker-v2-m3
LLM_TOP_K=8
LLM_CONTEXT_CHARACTERS=9000

Only one LLM provider is required. For another OpenAI-compatible API, use:

LLM_API_KEY=
LLM_BASE_URL=
LLM_MODEL=

Do not commit .env.

Journal Whitelist

Edit data/literature_mining/whitelist_journals.csv:

journal_name,issn,selected
Advanced Optical Materials,2195-1071,true
Organic Electronics,1566-1199,false

Only journals with selected=true are searched.

Running the Pipeline

Full pipeline

python3 pipeline.py

discovery → classification → download/parse → filter → chunking → embedding → chat

Build the vector store without opening chat:

python3 pipeline.py --no-chat

Run Literature Mining only

python3 pipeline.py --literature-only

discovery → classification → download/parse

Start from a selected stage

python3 pipeline.py --classification-only
python3 pipeline.py --download-only
python3 pipeline.py --rag-only
python3 pipeline.py --filter-only
python3 pipeline.py --chunking-only
python3 pipeline.py --embedding-only

Each command starts from that stage and continues to the end. For example:

--download-only  → download → filter → chunking → embedding → chat
--rag-only       → filter → chunking → embedding → chat
--chunking-only  → chunking → embedding → chat
--embedding-only → embedding → chat

Force a rebuild

python3 pipeline.py --rag-only --force
python3 pipeline.py --chunking-only --force
python3 pipeline.py --embedding-only --force

Without --force, valid checkpoints are skipped. --force removes generated outputs from the selected stage onward, but does not delete downloaded PDF/XML files in data/literature_mining/raw/.

Run individual modules

python3 -m literature_mining.api_openalex
python3 -m literature_mining.corpus_builder
python3 -m literature_mining.pipeline
python3 -m rag.filter
python3 -m rag.chunking
python3 -m rag.embedding
python3 -m rag.retrieval "What is ESIPT?"
python3 -m rag.llm_ans_gen "What is ESIPT?"

The recommended entry point is python3 pipeline.py.

What to Edit

Change

File

Project and data paths

project_config.py

Year range and OpenAlex queries

literature_mining/config.py

Request limits and download delays

literature_mining/config.py

Classification terms and categories

literature_mining/config.py

Categories allowed for download

literature_mining/config.py

Selected journals

data/literature_mining/whitelist_journals.csv

Publisher routing and download logic

literature_mining/publisher_tdm.py

PDF/XML parsing

literature_mining/parsers.py

RAG filter and chunk settings

rag/config.py

Embedding and reranker models

rag/config.py or .env

Metadata filters and retrieval settings

rag/config.py

LLM models and prompts

rag/config.py or .env

Checkpoints, stage order and --force

pipeline.py

Main Outputs

File

Content

openalex_records.json

Deduplicated OpenAlex metadata

classified_records.json

Records with categories and matched terms

full_records.json

Download status and parsed article content

rag_ready_records.json

Parsed records accepted for RAG

chunks.json

Text, table and figure chunks

faiss.index

Local FAISS index

embeddings.npy

Embedding matrix

vector_metadata.json

Chunk text and metadata aligned with FAISS

embedding_config.json

Embedding model, dimension and chunk hash

rag_answers.json

Questions, answers and sources

terminal.out

Pipeline log

Common Problems

A stage is skipped: its checkpoint is valid. Add --force to rebuild it.

An input file is missing: start from an earlier stage. For example, embedding requires chunks.json, while RAG filtering requires full_records.json.

Publisher returns 403 or 429: check the API token, institutional access and request limits. Wiley retry settings are in literature_mining/config.py.

Embedding uses too much memory: reduce EMBEDDING_BATCH_SIZE in rag/config.py or set EMBEDDING_DEVICE in .env.

Retrieval returns no chunks: disable or broaden the metadata filter and verify vector_metadata.json.

Literature Mining Architecture

┌──────────────────────┐  ┌─────────────────────────┐  ┌──────────────────────┐
│ .env                 │  │ whitelist_journals.csv  │  │ literature_mining/   │
│ API keys and tokens  │  │ journal + ISSN + select │  │ config.py            │
└──────────┬───────────┘  └────────────┬────────────┘  │ years, queries, rules│
           │                           │               └──────────┬───────────┘
           └───────────────────────────┴──────────────────────────┘
                                       │
                                       ▼
                          ┌────────────────────────┐
                          │ OpenAlex Discovery     │
                          │ journal × query × year │
                          └────────────┬───────────┘
                                       ▼
                          ┌────────────────────────┐
                          │ Normalize and Dedupe   │
                          │ DOI + article metadata │
                          └────────────┬───────────┘
                                       ▼
                            openalex_records.json
                                       │
                                       ▼
                          ┌────────────────────────┐
                          │ Classification         │
                          │ review / experimental  │
                          │ computational / both   │
                          │ general / other/noise  │
                          └────────────┬───────────┘
                                       ▼
                           classified_records.json
                                       │
                  ┌────────────────────┴────────────────────┐
                  │ category is downloadable               │ otherwise
                  ▼                                         ▼
       ┌────────────────────────┐                         skipped
       │ Publisher Routing      │
       │ Elsevier XML           │
       │ Wiley TDM PDF          │
       │ Crossref/OpenAlex OA   │
       └────────────┬───────────┘
                    ▼
            downloaded PDF/XML
                    │
                    ▼
       ┌────────────────────────┐
       │ Unified Parser         │
       │ sections + paragraphs  │
       │ tables + figures       │
       └────────────┬───────────┘
                    ▼
            full_records.json

RAG Architecture

full_records.json
        │
        ▼
┌──────────────────────────┐
│ RAG Filter               │
│ parsed records           │
│ minimum full-text length │
└────────────┬─────────────┘
             ▼
   rag_ready_records.json
             │
             ▼
┌──────────────────────────┐
│ Chunking                 │
│ noise removal            │
│ dehyphenation            │
│ text/table/figure chunks │
└────────────┬─────────────┘
             ▼
         chunks.json
             │
             ▼
┌──────────────────────────┐
│ SentenceTransformer      │
│ normalized embeddings    │
│ FAISS IndexFlatIP        │
└────────────┬─────────────┘
             ▼
vector_store/
├── faiss.index
├── embeddings.npy
├── vector_metadata.json
└── embedding_config.json
             │
             │                user question
             │                      │
             └──────────┬───────────┘
                        ▼
             ┌──────────────────────┐
             │ Retrieval            │
             │ metadata filter      │
             │ dense search + BM25  │
             │ RRF fusion           │
             │ cross-encoder rerank │
             └──────────┬───────────┘
                        ▼
                top evidence chunks
                        │
                        ▼
             ┌──────────────────────┐
             │ LLM Answer           │
             │ grounded response    │
             │ numbered citations   │
             │ DOI source metadata  │
             └──────────┬───────────┘
                        ▼
                 rag_answers.json