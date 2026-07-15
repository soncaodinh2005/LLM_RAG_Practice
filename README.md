# ESIPST OLED Literature RAG

## Goal

Build a compact Retrieval-Augmented Generation (RAG) system for ESIPST research practice, focusing on OLED optical properties.

The system should:

- collect relevant OLED papers;
- store DOI, journal, year, abstract, and source query;
- retrieve evidence about `λ_em`, PLQY, and EQE;
- generate answers with experimental conditions and DOI references;
- return `insufficient_evidence` when the corpus does not contain enough information.

---

## Overall Model

```text
Search Queries
      │
      ▼
┌──────────────────────────┐
│ 1. Literature Mining     │
│ OpenAlex → clean → DOI   │
└────────────┬─────────────┘
             ▼
┌──────────────────────────┐
│ 2. Corpus Processing     │
│ abstract/full text       │
│ clean → chunk → metadata │
└────────────┬─────────────┘
             ▼
┌──────────────────────────┐
│ 3. Retrieval             │
│ question → top-k chunks  │
└────────────┬─────────────┘
             ▼
┌──────────────────────────┐
│ 4. Answer Generation     │
│ evidence → LLM → answer  │
└──────────────────────────┘
```

---

# Cluster 1 — Literature Mining

## Purpose

Discover relevant OLED papers and build the raw paper database.

```text
Configured Queries
       │
       ▼
OpenAlex API
       │
       ▼
Journal and Year Filters
       │
       ▼
Normalize DOI
       │
       ▼
Remove Duplicates
       │
       ▼
papers.json
```

## Main Modules

```text
literature_mining/
├── config.py
├── api_openalex.py
├── doi_discovery.py
└── utils.py
```

### Module Roles

```text
config.py
  → queries, years, paths, API settings

api_openalex.py
  → call OpenAlex
  → retrieve DOI and abstract
  → save raw paper records

doi_discovery.py
  → manage DOI records
  → prepare data for later processing

utils.py
  → normalize DOI
  → reconstruct OpenAlex abstracts
  → shared helper functions
```

## Output Record

```json
{
  "doi": "10.xxxx/xxxxx",
  "journal": "Example Journal",
  "publisher": "Example Publisher",
  "year": 2025,
  "work_type": "article",
  "source_query": "TADF OLED external quantum efficiency",
  "category": "target_specific",
  "abstract": "Paper abstract..."
}
```

---

# Cluster 2 — Corpus Processing

## Purpose

Convert raw paper records into searchable RAG documents.

```text
Paper Metadata
      │
      ▼
Text Cleaning
      │
      ▼
Abstract / Full-Text Selection
      │
      ▼
Text Chunking
      │
      ▼
Attach Metadata
      │
      ▼
RAG Corpus
```

## Small Model

```text
Input:
  title + abstract + DOI

Processing:
  clean text
  split into chunks
  preserve paper metadata

Output:
  chunks.json
```

## Chunk Record

```json
{
  "chunk_id": "10.xxxx_xxxxx_001",
  "doi": "10.xxxx/xxxxx",
  "text": "Relevant scientific text...",
  "journal": "Example Journal",
  "year": 2025,
  "category": "target_specific"
}
```

---

# Cluster 3 — Retrieval

## Purpose

Find the most relevant evidence for a user question.

```text
User Question
      │
      ▼
Query Processing
      │
      ├── material name
      ├── target property
      └── measurement condition
      │
      ▼
Search RAG Corpus
      │
      ▼
Rank Relevant Chunks
      │
      ▼
Top-k Evidence
```

## Retrieval Model

```text
Question
   │
   ├── keyword matching
   ├── semantic similarity
   └── metadata filtering
   │
   ▼
Top-k paper chunks
```

Possible filters:

```text
year
journal
material class
property type
measurement phase
```

---

# Cluster 4 — Answer Generation

## Purpose

Generate an answer using only retrieved scientific evidence.

```text
Question
   +
Retrieved Evidence
      │
      ▼
Grounded Prompt
      │
      ▼
LLM
      │
      ▼
Answer + Conditions + DOI
```

## Generation Rules

The model must:

- use only retrieved evidence;
- preserve different reported values;
- distinguish solution, film, and OLED-device measurements;
- keep PLQY and EQE as separate properties;
- attach DOI evidence to important claims;
- avoid inventing missing values.

## Output Model

```json
{
  "question": "What are the emission wavelength and EQE of material X?",
  "answer": "The corpus reports...",
  "results": [
    {
      "lambda_em_nm": 520,
      "EQE_max_percent": 25.4,
      "measurement_phase": "OLED_device",
      "doi": "10.xxxx/xxxxx"
    }
  ],
  "status": "answered"
}
```

When no reliable evidence is found:

```json
{
  "question": "What is the EQE of material Z?",
  "answer": "Insufficient evidence in the current corpus.",
  "results": [],
  "status": "insufficient_evidence"
}
```

---

# Complete RAG Flow

```text
OpenAlex
   │
   ▼
Raw Paper Records
   │
   ▼
Clean and Chunk Text
   │
   ▼
Build Searchable Corpus
   │
   ▼
User Question
   │
   ▼
Retrieve Top-k Evidence
   │
   ▼
LLM Grounded Answer
   │
   ▼
Answer + Property + Condition + DOI
```

---

# Minimal Project Structure

```text
LLM_RAG_Practice/
├── data/
│   ├── papers.json
│   └── chunks.json
├── literature_mining/
│   ├── __init__.py
│   ├── config.py
│   ├── api_openalex.py
│   ├── doi_discovery.py
│   └── utils.py
├── rag/
│   ├── corpus.py
│   ├── retriever.py
│   ├── prompt.py
│   ├── generator.py
│   └── pipeline.py
├── .env
├── .gitignore
├── requirements.txt
└── README.md
```

---

# Main Question Types

```text
What is the emission wavelength of material X?

What PLQY values are reported for material X?

What is the maximum EQE of material X?

Compare the optical properties of material X and material Y.

Which OLED materials emit between 450 and 480 nm?
```

---

# Final Objective

```text
Literature discovery
→ corpus construction
→ evidence retrieval
→ grounded answer generation
```

The final system should provide concise, evidence-based answers about OLED optical properties without inventing unsupported scientific data
