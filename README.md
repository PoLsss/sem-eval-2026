# MTRAG Benchmark - Codebase Documentation

> **Multi-Turn RAG Benchmark** — A comprehensive retrieval and generation pipeline for the MTRAG shared task.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Folder Structure](#2-folder-structure)
3. [Subtask A — Development Phase (Detailed)](#3-subtask-a--development-phase)
4. [Subtask A — Test Phase (Detailed)](#4-subtask-a--test-phase)
5. [Subtask C — Generation (Placeholder)](#5-subtask-c--generation)

---

## 1. Project Overview

This codebase implements a **Multi-Turn Retrieval-Augmented Generation (RAG)** pipeline for the MTRAG benchmark competition. The benchmark evaluates RAG systems on multi-turn conversational queries across 4 domains:

| Domain | Corpus File | Description |
|--------|-------------|-------------|
| **ClapNQ** | `clapnq.jsonl` | Questions from ClapNQ QA dataset |
| **Cloud** | `cloud.jsonl` | IBM Cloud documentation |
| **FiQA** | `fiqa.jsonl` | Financial QA dataset |
| **Govt** | `govt.jsonl` | Government documents |

The project is organized into two main execution phases:
- **`subtask_A/`** — Development & validation pipeline (tested on provided dev data with ground-truth qrels)
- **`subtask_A_testphase/`** — Official test phase pipeline (runs on blind test data from organizers)

---

## 2. Folder Structure

```
mt-rag-benchmark/
│
├── corpora/                          # Document corpora (knowledge base)
│   └── passage_level/                # Passage-level corpus files
│       ├── clapnq.jsonl              # ClapNQ domain passages
│       ├── cloud.jsonl               # IBM Cloud domain passages
│       ├── fiqa.jsonl                # FiQA domain passages
│       └── govt.jsonl                # Govt domain passages
│
├── human/                            # Human-annotated data (from benchmark organizers)
│   ├── conversations/
│   │   └── conversations.json        # Raw multi-turn conversation data
│   ├── evaluations/                  # Human evaluation data
│   │   ├── RAG.json
│   │   ├── reference.json
│   │   ├── reference+RAG.json
│   │   └── reference_subset_with_human_evaluations.json
│   ├── generation_tasks/             # Generation task input/output files
│   │   ├── RAG.jsonl
│   │   ├── reference.jsonl
│   │   └── reference+RAG.jsonl
│   ├── retrieval_tasks/              # Retrieval task data (dev set)
│   │   ├── clapnq/                   # Per-domain query files + qrels
│   │   │   ├── clapnq_questions.jsonl
│   │   │   ├── clapnq_rewrite.jsonl
│   │   │   ├── clapnq_lastturn.jsonl
│   │   │   └── qrels/dev.tsv
│   │   ├── cloud/
│   │   ├── fiqa/
│   │   └── govt/
│   └── retrieval_tasks_temp/         # Temporary/experimental retrieval data
│
├── scripts/                          # Utility & evaluation scripts
│   ├── conversations2retrieval.py    # Converts raw conversations → BEIR retrieval format
│   └── evaluation/                   # Official evaluation toolkit
│       ├── run_retrieval_eval.py     # Retrieval evaluation (NDCG, Recall)
│       ├── run_generation_eval.py    # Generation evaluation (ROUGE, BERTScore, LLM judges)
│       ├── run_algorithmic.py        # Algorithmic metrics (Recall, RougeL, BERTScore, etc.)
│       ├── judge_wrapper.py          # LLM-as-judge wrapper
│       ├── judge_utils.py            # Judge utility functions
│       ├── azure_openai_client.py    # Azure OpenAI API client
│       ├── huggingface_client.py     # HuggingFace model client
│       ├── config.yaml               # Algorithmic evaluator config
│       ├── format_checker.py         # Submission format validator
│       └── requirements.txt          # Evaluation dependencies
│
├── subtask_A/                        # DEVELOPMENT PHASE — Retrieval pipeline
│   ├── main.py                       # Main pipeline orchestrator
│   ├── config.py                     # Configuration management
│   ├── data_loader.py                # Data loading utilities
│   ├── embedding_generator.py        # Embedding generation (BAAI/bge-m3)
│   ├── index_builder.py              # FAISS index construction
│   ├── retrieval_engine.py           # Retrieval + result saving
│   ├── reranker.py                   # LLM-based reranking (GPT-4o-mini)
│   ├── create_input_files.py         # Converts raw queries → pipeline input format
│   ├── build_index.py               # Standalone index building script
│   ├── device_utils.py              # CUDA/CPU device detection
│   ├── examples.py                  # Usage examples
│   ├── indexes/                     # Pre-built FAISS indexes
│   ├── input_data/                  # Formatted input files
│   ├── results/                     # Pipeline output results
│   └── results_summary.csv          # Aggregated evaluation metrics
│
├── subtask_A_testphase/             # TEST PHASE — Official submission pipeline
│   ├── main.py                      # Test phase pipeline (merged approach)
│   ├── config.py                    # Test phase configuration
│   ├── data_loader.py               # Data loading utilities
│   ├── embedding_generator.py       # Embedding generation (BAAI/bge-m3)
│   ├── index_builder.py             # FAISS index construction
│   ├── retrieval_engine.py          # Retrieval engine
│   ├── reranker.py                  # LLM-based reranker (GPT-4o-mini)
│   ├── hybrid_search.py             # Hybrid BM25 + FAISS search (LangChain)
│   ├── create_input_files.py        # Input file generator
│   ├── verify_setup.py              # Environment & dependency checker
│   ├── device_utils.py              # Device detection
│   ├── data_test_phase/             # Test data from organizers
│   │   ├── rag_taskAC_lastturn.jsonl
│   │   ├── rag_rewritten.jsonl
│   │   └── ...
│   ├── indexes/                     # FAISS indexes for test data
│   └── results/                     # Final submission results
│
├── subtaskC/                        # GENERATION SUBTASK (placeholder)
│   └── submission.jsonl             # Submission file
│
├── synthetic/                       # Synthetic/augmented data
│   ├── conversations/
│   ├── evaluations/
│   └── generation_tasks/
│
├── docs/                            # Documentation
├── .env                             # Environment variables (API keys, model config)
└── README.md                        # Original benchmark README
```

### Folder Purpose Summary

| Folder | Purpose |
|--------|---------|
| `corpora/` | Source document collections (knowledge base) for all 4 domains |
| `human/` | Human-annotated benchmark data: conversations, queries, qrels, generation tasks |
| `scripts/` | Data conversion scripts and official evaluation toolkit |
| `subtask_A/` | **Dev phase** retrieval pipeline — build, test, and evaluate on provided dev data |
| `subtask_A_testphase/` | **Test phase** retrieval pipeline — official run on blind test data |
| `subtaskC/` | Generation subtask — *placeholder, to be implemented* |
| `synthetic/` | Synthetic/augmented conversation and evaluation data |
| `docs/` | Project documentation |

---

## 3. Subtask A — Development Phase

### 3.1 Overview

The `subtask_A/` folder contains the complete retrieval pipeline used during development. It processes **3 types of queries** per domain:

| Query Type | Description |
|-----------|-------------|
| `questions` | Extracted individual questions from each conversation turn |
| `rewrite` | LLM-rewritten queries that incorporate conversation context |
| `lastturn` | Only the last user turn in the conversation |

### 3.2 Key Models & Technologies

| Component | Technology | Details |
|-----------|-----------|---------|
| **Embedding Model** | `BAAI/bge-m3` | Multilingual embedding model, 1024-dim, max 8192 tokens |
| **Vector Index** | FAISS (`IndexFlatIP`) | Cosine similarity via Inner Product on normalized vectors |
| **Reranking LLM** | `gpt-4o-mini`  | LLM-as-a-judge reranker with JSON structured output |
| **Framework** | SentenceTransformers + FAISS | Dense retrieval with exact search |
| **Device** | CUDA (auto-detect, fallback to CPU) | Configurable via `.env` |

### 3.3 Module Descriptions

| File | Responsibility |
|------|---------------|
| `main.py` | Orchestrates the full pipeline: load → index → retrieve → rerank → save → evaluate |
| `config.py` | Loads settings from `.env`: model name, paths, datasets, query types, device |
| `data_loader.py` | Loads corpus (JSONL), queries, qrels (TSV), and MTRAGEval format files |
| `embedding_generator.py` | Wraps `SentenceTransformer` to encode documents and queries into dense vectors |
| `index_builder.py` | Builds, saves, loads, and searches FAISS indexes; manages doc_id ↔ index mapping |
| `retrieval_engine.py` | Combines embedding + index to perform retrieval; saves results in TSV/JSONL/MTRAGEval formats |
| `reranker.py` | LLM-based reranking: sends query + retrieved chunks to GPT-4o-mini, gets reordered ranking |
| `create_input_files.py` | Converts raw BEIR-format queries into MTRAGEval pipeline input format |
| `build_index.py` | Standalone script to pre-build FAISS indexes for all domains |
| `device_utils.py` | Auto-detects CUDA availability; returns `'cuda'` or `'cpu'` |
| `examples.py` | Example usage scripts demonstrating individual components |

### 3.4 Pipeline Workflow (Step-by-Step)

#### Phase 1: Data Preparation (One-time)

```
1. create_input_files.py
   ├── Reads: human/retrieval_tasks/{domain}/{domain}_{query_type}.jsonl
   ├── Parses multi-turn conversation format (|user|: ... |agent|: ...)
   └── Writes: subtask_A/input_data/{domain}_{query_type}_input.jsonl

2. build_index.py
   ├── For each domain (clapnq, cloud, fiqa, govt):
   │   ├── Load corpus from corpora/passage_level/{domain}.jsonl
   │   ├── Encode all passages → BAAI/bge-m3 → 1024-dim vectors
   │   └── Build FAISS IndexFlatIP → Save to subtask_A/indexes/{domain}/
   └── Outputs: faiss.index, doc_ids.pkl, metadata.pkl per domain
```

#### Phase 2: Main Retrieval Pipeline (`main.py`)

```
For each domain × query_type combination:

STEP 1: Load Configuration
   └── Config() reads .env → embedding_model, device, datasets, query_types

STEP 2: Initialize Components
   ├── EmbeddingGenerator (BAAI/bge-m3, 1024-dim, max_seq=8192)
   ├── IndexBuilder (FAISS, cosine similarity)
   ├── RetrievalEngine (embedding + index)
   └── LLMReranker (gpt-4o-mini, retrieve_k=20, final_k=10)

STEP 3: Load Corpus
   └── DataLoader.load_corpus("corpora/passage_level/{domain}.jsonl")

STEP 4: Build/Load FAISS Index
   ├── If index exists → load from disk
   └── If not → encode corpus with BAAI/bge-m3 → build FAISS index

STEP 5: Load Queries
   └── DataLoader.load_queries_from_mtrageval("input_data/{domain}_{type}_input.jsonl")

STEP 6: Retrieve Top-10 Documents (Dense Retrieval)
   ├── Encode queries with BAAI/bge-m3
   ├── Search FAISS index (Inner Product / cosine similarity)
   ├── Return top-10 (doc_id, score) per query
   │
   └── [SPECIAL: lastturn query type]
       ├── Retrieve top-10 from lastturn queries
       ├── Retrieve top-10 from rewrite queries (same domain)
       └── Merge results (deduplicate by doc_id) → ~10-20 candidates

STEP 7: Rerank with LLM (GPT-4o-mini)
   ├── For each query:
   │   ├── Send query + top-K document chunks to GPT-4o-mini
   │   ├── System prompt: "You are a document re-ranker..."
   │   ├── LLM returns JSON: {"order": [ranked chunk IDs]}
   │   └── Reorder documents by LLM ranking
   └── Return top-10 after reranking

STEP 8: Save Results
   ├── TSV format: query-id → corpus-id → score
   └── JSONL format (MTRAGEval submission format)

STEP 9: Evaluate
   ├── Load qrels from human/retrieval_tasks/{domain}/qrels/dev.tsv
   ├── Compute NDCG@{1,3,5,10} and Recall@{1,3,5,10}
   └── Export summary to results_summary.csv
```

### 3.5 Execution Flow Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                    START: main.py                               │
└─────────────────┬───────────────────────────────────────────────┘
                  │
┌─────────────────▼───────────────────────────────────────────────┐
│         STEP 1: LOAD CONFIGURATION                              │
│  • Read .env: embedding model, device, datasets, query types   │
└─────────────────┬───────────────────────────────────────────────┘
                  │
┌─────────────────▼───────────────────────────────────────────────┐
│      STEP 2: INITIALIZE COMPONENTS                              │
├─────────────────────────────────────────────────────────────────┤
│ ┌──────────────────────────────────────────────────────────┐   │
│ │ EmbeddingGenerator: BAAI/bge-m3 (1024-dim, max=8192)    │   │
│ ├──────────────────────────────────────────────────────────┤   │
│ │ IndexBuilder: FAISS IndexFlatIP (Cosine Similarity)     │   │
│ ├──────────────────────────────────────────────────────────┤   │
│ │ RetrievalEngine: Combine embedding + index              │   │
│ ├──────────────────────────────────────────────────────────┤   │
│ │ LLMReranker: gpt-4o-mini (retrieve_k=10-20, final_k=10)   │   │
│ └──────────────────────────────────────────────────────────┘   │
└─────────────────┬───────────────────────────────────────────────┘
                  │
┌─────────────────▼───────────────────────────────────────────────┐
│   FOR EACH DOMAIN: clapnq, cloud, fiqa, govt                   │
└─────────────────┬───────────────────────────────────────────────┘
                  │
         ┌────────▼────────┐
         │ FOR EACH QUERY  │ q: questions, r: rewrite, l: lastturn
         │ TYPE: q, r, l   │
         └────────┬────────┘
                  │
┌─────────────────▼───────────────────────────────────────────────┐
│         STEP 3: LOAD CORPUS                                     │
│  • Load from corpora/passage_level/{domain}.jsonl              │
└─────────────────┬───────────────────────────────────────────────┘
                  │
         ┌────────▼────────────────┐
         │ Index exists?           │
         └────┬──────────────┬─────┘
        YES   │              │   NO
              │              │
    ┌─────────▼─┐    ┌───────▼──────────────┐
    │ Load from  │    │ Encode corpus with  │
    │ disk       │    │ BAAI/bge-m3 →       │
    │            │    │ Build FAISS → Save  │
    └─────────┬──┘    └───────┬──────────────┘
              │               │
              └───────┬───────┘
                      │
┌─────────────────────▼────────────────────────────────────────────┐
│         STEP 4: LOAD QUERIES                                    │
│  • Load from input_data/{domain}_{type}_input.jsonl            │
└─────────────────┬─────────────────────────────────────────────────┘
                  │
         ┌────────▼────────────────┐
         │ Query Type?             │
         └────┬──────────────┬─────┘
  questions   │              │  lastturn
    /rewrite  │              │
         ┌────▼────┐    ┌────▼────────────────────┐
         │Retrieve │    │Retrieve from lastturn   │
         │Top-20   │    │+                        │
         │(single) │    │Retrieve from rewrite    │
         │         │    │Merge & Deduplicate      │
         └────┬────┘    └────┬───────────────────┘
              │              │
              └──────┬───────┘
                     │
┌────────────────────▼──────────────────────────────────────────────┐
│         STEP 5: LLM RERANKING (GPT-4o-mini)                      │
├────────────────────────────────────────────────────────────────────┤
│ • Send: query + top-K document chunks                             │
│ • System prompt: "You are a document re-ranker..."               │
│ • Response: JSON {"order": [ranked chunk IDs]}                  │
│ • Output: Reorder documents by LLM ranking                        │
│ • Return: Top-10 after reranking                                  │
└────────────────┬──────────────────────────────────────────────────┘
                 │
┌────────────────▼──────────────────────────────────────────────────┐
│         STEP 6: SAVE RESULTS                                      │
│  • TSV format: query-id → corpus-id → score                      │
│  • JSONL format (MTRAGEval submission)                            │
└────────────────┬──────────────────────────────────────────────────┘
                 │
┌────────────────▼──────────────────────────────────────────────────┐
│         STEP 7: EVALUATE                                          │
│  • Load qrels from human/retrieval_tasks/{domain}/qrels/dev.tsv  │
│  • Compute: NDCG@{1,3,5,10}, Recall@{1,3,5,10}                  │
│  • Export: results_summary.csv                                    │
└────────────────┬──────────────────────────────────────────────────┘
                 │
         ┌───────▼──────────┐
         │ Next query type? │ ──(loop)──→ FOR EACH QUERY TYPE
         └───────┬──────────┘
                 │ No
         ┌───────▼──────────┐
         │ Next domain?     │ ──(loop)──→ FOR EACH DOMAIN
         └───────┬──────────┘
                 │ No
┌────────────────▼──────────────────────────────────────────────────┐
│              END: PIPELINE COMPLETE                               │
│       All results saved & evaluated                                │
└───────────────────────────────────────────────────────────────────┘
```

### 3.6 Reranking Detail

The reranker (`reranker.py`) uses the following approach:

1. **Input**: Query text + top-K retrieved document chunks (with content)
2. **LLM Call**: Sends a structured prompt to `gpt-4o-mini` via LiteLLM:
   - **System Prompt**: Instructs the model to act as a document re-ranker
   - **User Prompt**: Contains the question and numbered chunks
   - **Response Format**: JSON object `{"order": [3, 1, 5, 2, 4, ...]}`
3. **Output**: Documents reordered by LLM's relevance judgment, truncated to `final_k=10`
4. **Retry Strategy**: Exponential backoff (min=2s, max=10s) on API failures
5. **Fallback**: Returns original order if LLM call fails

### 3.7 Configuration Parameters

| Parameter | Default Value | Description |
|-----------|--------------|-------------|
| `EMBEDDING_MODEL` | `BAAI/bge-m3` | HuggingFace embedding model |
| `EMBEDDING_DIMENSION` | `1024` | Embedding vector dimension |
| `MAX_SEQ_LENGTH` | `8192` | Maximum input sequence length |
| `BATCH_SIZE` | `32` | Encoding batch size |
| `SIMILARITY_METRIC` | `cosine` | FAISS similarity metric |
| `RETRIEVAL_K` | `20` | Initial retrieval count |
| `FINAL_K` | `10` | Final count after reranking |
| `DOMAINS` | `clapnq,cloud,fiqa,govt` | Domains to process |
| `QUERY_TYPES` | `questions,rewrite,lastturn` | Query types to evaluate |

---

## 4. Subtask A — Test Phase

### 4.1 Overview

The `subtask_A_testphase/` folder contains the **official test phase pipeline**. Unlike the dev phase which processes each query type separately, the test phase uses a **merged retrieval strategy** that combines `lastturn` and `rewritten` queries for every task.

### 4.2 Key Differences from Dev Phase

| Aspect | Dev Phase (`subtask_A/`) | Test Phase (`subtask_A_testphase/`) |
|--------|--------------------------|--------------------------------------|
| Input Data | Per-domain, per-query-type files | Two unified files: `rag_taskAC_lastturn.jsonl` + `rag_rewritten.jsonl` |
| Query Grouping | By domain + query type | By **Collection** field in input data |
| Retrieval Strategy | Separate per query type (lastturn merges with rewrite) | **Always** merge lastturn + rewrite for every query |
| Evaluation | Automatic (qrels available) | No qrels — blind test, submission-only |
| Output | Per-domain TSV + JSONL | Single unified JSONL submission file |
| Additional Module | — | `hybrid_search.py` (BM25 + FAISS hybrid, experimental) |
| Test Mode | — | `--test` flag: process only 3 queries per collection |

### 4.3 Key Models & Technologies

| Component | Technology | Details |
|-----------|-----------|---------|
| **Embedding Model** | `BAAI/bge-m3` | Same as dev phase — 1024-dim, max 8192 tokens |
| **Vector Index** | FAISS (`IndexFlatIP`) | Cosine similarity |
| **Reranking LLM** | `gpt-4o-mini` (via LiteLLM) | JSON structured output reranking |
| **Hybrid Search** | BM25 (LangChain) + FAISS | Optional: weighted combination (0.3 BM25 + 0.7 Vector) |

### 4.4 Module Descriptions

| File | Responsibility |
|------|---------------|
| `main.py` | Test phase orchestrator: load both input files → group by collection → merged retrieval → rerank → save |
| `config.py` | Test phase config: maps collection names (long/short) to corpus files and index paths |
| `hybrid_search.py` | Experimental hybrid search combining BM25 (lexical) + FAISS (semantic) via LangChain |
| `verify_setup.py` | Checks all dependencies, data files, indexes, and environment are correctly set up |
| Other modules | Same as dev phase (`data_loader.py`, `embedding_generator.py`, `index_builder.py`, `retrieval_engine.py`, `reranker.py`) |

### 4.5 Pipeline Workflow (Step-by-Step)

```
STEP 1: Load Configuration
   └── Config() → embedding model, index paths, input/output file paths

STEP 2: Initialize Components
   ├── EmbeddingGenerator (BAAI/bge-m3)
   ├── IndexBuilder (FAISS)
   ├── RetrievalEngine
   └── LLMReranker (gpt-4o-mini, retrieval_k=20, final_k=10)

STEP 3: Load BOTH Input Files
   ├── lastturn_file: data_test_phase/rag_taskAC_lastturn.jsonl
   └── rewrite_file:  data_test_phase/rag_rewritten.jsonl
   
   For each file:
   ├── Parse JSONL entries
   ├── Extract query text from user utterances
   ├── Group tasks by Collection field
   └── Create Query objects (task_id → query_text)

STEP 4: Process Each Collection
   For each collection (clapnq, fiqa, govt, ibmcloud):
   
   4a. Load Corpus
       └── corpora/passage_level/{mapped_name}.jsonl
   
   4b. Build/Load FAISS Index
       ├── If exists → load from subtask_A_testphase/indexes/{name}/
       └── If not → encode with BAAI/bge-m3 → build → save
   
   4c. Retrieve Top-10 from LASTTURN queries
       └── BAAI/bge-m3 encode → FAISS search → top-10
   
   4d. Retrieve Top-10 from REWRITTEN queries
       └── BAAI/bge-m3 encode → FAISS search → top-10
   
   4e. Merge & Deduplicate
       ├── Combine both result sets
       ├── For duplicate doc_ids: keep highest score
       └── Sort by score descending → ~10-20 unique candidates
   
   4f. Rerank with GPT-4o-mini
       ├── Use REWRITTEN query text as reranking query
       ├── Send merged candidates + query to LLM
       ├── LLM returns ranked order
       └── Select top-10

STEP 5: Save Results
   └── Single JSONL file: subtask_A_testphase/results/16_1_rewritre_lastturn_5_mini.jsonl
       Each line: {conversation_id, task_id, Collection, input (from lastturn), contexts[{doc_id, text, score}]}
```

### 4.6 Execution Flow Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                    START: main.py                               │
└─────────────────┬───────────────────────────────────────────────┘
                  │
┌─────────────────▼───────────────────────────────────────────────┐
│         STEP 1: LOAD CONFIGURATION                              │
└─────────────────┬───────────────────────────────────────────────┘
                  │
┌─────────────────▼────────────────────────────────────────────────┐
│      STEP 2: INITIALIZE COMPONENTS                               │
│  • EmbeddingGenerator: BAAI/bge-m3                              │
│  • IndexBuilder: FAISS IndexFlatIP                             │
│  • RetrievalEngine: Embedding + Index                          │
│  • LLMReranker: gpt-4o-mini (retrieval_k=20, final_k=10)      │
└─────────────────┬───────────────────────────────────────────────┘
                  │
         ┌────────┴────────┐
         │                 │
    ┌────▼─────────┐  ┌────▼──────────┐
    │STEP 3: Load  │  │STEP 3: Load   │
    │lastturn file │  │rewrite file   │
    │              │  │               │
    │rag_taskAC_   │  │rag_rewritten. │
    │lastturn.jsonl│  │jsonl          │
    └────┬─────────┘  └────┬──────────┘
         │                 │
         └────────┬────────┘
                  │
    ┌─────────────▼─────────────┐
    │ Group by Collection +     │
    │ Create Query objects      │
    │                           │
    │ Collections: clapnq,      │
    │ fiqa, govt, ibmcloud      │
    └─────────────┬─────────────┘
                  │
    ┌─────────────▼──────────────────┐
    │  FOR EACH COLLECTION           │
    └─────────────┬──────────────────┘
                  │
┌─────────────────▼───────────────────────────────────────────────┐
│         STEP 4: LOAD CORPUS FOR COLLECTION                      │
│         corpora/passage_level/{mapped_name}.jsonl              │
└─────────────────┬───────────────────────────────────────────────┘
                  │
         ┌────────▼────────────────┐
         │ Index exists?           │
         └────┬──────────────┬─────┘
        YES   │              │   NO
              │              │
    ┌─────────▼─┐    ┌───────▼──────────────┐
    │ Load from  │    │ Encode corpus with  │
    │ disk       │    │ BAAI/bge-m3 →       │
    │            │    │ Build FAISS → Save  │
    └─────────┬──┘    └───────┬──────────────┘
              │               │
              └───────┬───────┘
                      │
┌─────────────────────▼────────────────────────────────────────────┐
│         STEP 5: DUAL RETRIEVAL - Part A                         │
│  • Query Type: LASTTURN                                          │
│  • Encode with BAAI/bge-m3                                       │
│  • FAISS search → TOP-10 documents                              │
└─────────────────┬────────────────────────────────────────────────┘
                  │
┌─────────────────▼────────────────────────────────────────────────┐
│         STEP 5: DUAL RETRIEVAL - Part B                         │
│  • Query Type: REWRITTEN                                         │
│  • Encode with BAAI/bge-m3                                       │
│  • FAISS search → TOP-10 documents                              │
└─────────────────┬────────────────────────────────────────────────┘
                  │
┌─────────────────▼────────────────────────────────────────────────┐
│         STEP 6: MERGE & DEDUPLICATE                             │
│  • Combine both result sets                                      │
│  • For duplicate doc_ids: Keep highest score                    │
│  • Sort by score descending                                     │
│  • Result: ~10-20 unique candidates                             │
└─────────────────┬────────────────────────────────────────────────┘
                  │
┌─────────────────▼────────────────────────────────────────────────┐
│         STEP 7: LLM RERANKING (GPT-4o-mini)                    │
├────────────────────────────────────────────────────────────────────┤
│ • Query Input: REWRITTEN query text (full context)              │
│ • Documents: All merged candidates (~10-20 docs)               │
│ • System Prompt: "You are a document re-ranker..."             │
│ • LLM Response: JSON {"order": [ranked chunk IDs]}            │
│ • Output: Reorder by LLM judgement → TOP-10                    │
└─────────────────┬────────────────────────────────────────────────┘
                  │
         ┌────────▼────────┐
         │ Next collection?│ ──(loop)──→ FOR EACH COLLECTION
         └────────┬────────┘
                  │ No
┌─────────────────▼────────────────────────────────────────────────┐
│         STEP 8: SAVE ALL RESULTS                                │
│  • Output file: Single JSONL submission file                     │
│  • Path: subtask_A_testphase/results/                            │
│         16_1_rewritre_lastturn_5_mini.jsonl                     │
│  • Format: {conversation_id, task_id, Collection,              │
│            input, contexts[{doc_id, text, score}]}             │
└─────────────────┬────────────────────────────────────────────────┘
                  │
┌─────────────────▼────────────────────────────────────────────────┐
│              END: PIPELINE COMPLETE                              │
│              All queries retrieved & reranked                    │
│              Submission file ready                                │
└───────────────────────────────────────────────────────────────────┘
```

### 4.7 Merged Retrieval Strategy Detail

The test phase uses a **dual-query merged retrieval** approach:

```
┌────────────────────────────────────────┬────────────────────────────────────┐
│         QUERY INPUT (Phase 1)          │      QUERY INPUT (Phase 2)        │
├────────────────────────────────────────┼────────────────────────────────────┤
│ LASTTURN Query                         │ REWRITTEN Query                    │
│                                        │                                    │
│ e.g. "Tell me more about Y."          │ e.g. "...X... Y..."              │
│ (only last user message)               │ (full conversation context)        │
└────────┬───────────────────────────────┴──────────┬───────────────────────┘
         │                                          │
         │                                          │
    ┌────▼──────────────────┐              ┌────────▼─────────────────┐
    │ STEP 1A:              │              │ STEP 1B:                │
    │ Encode with           │              │ Encode with             │
    │ BAAI/bge-m3           │              │ BAAI/bge-m3             │
    │ (1024-dim vectors)    │              │ (1024-dim vectors)      │
    └────┬──────────────────┘              └────────┬─────────────────┘
         │                                          │
    ┌────▼──────────────────┐              ┌────────▼─────────────────┐
    │ STEP 2A:              │              │ STEP 2B:                │
    │ FAISS Search          │              │ FAISS Search            │
    │ IndexFlatIP           │              │ IndexFlatIP             │
    │ (Cosine similarity)   │              │ (Cosine similarity)     │
    └────┬──────────────────┘              └────────┬─────────────────┘
         │                                          │
    ┌────▼──────────────────┐              ┌────────▼─────────────────┐
    │ RESULT 1A:            │              │ RESULT 1B:              │
    │ Top-10 documents      │              │ Top-10 documents        │
    │ from lastturn query   │              │ from rewritten query    │
    │                       │              │                         │
    │ Score: [0.92, 0.91,   │              │ Score: [0.88, 0.85,     │
    │         0.89, ...]    │              │         0.84, ...]      │
    └────┬──────────────────┘              └────────┬─────────────────┘
         │                                          │
         └──────────────────┬───────────────────────┘
                            │
        ┌───────────────────▼───────────────────┐
        │   STEP 3: MERGE & DEDUPLICATE        │
        ├───────────────────────────────────────┤
        │ • Combine both result sets            │
        │ • For duplicate doc_ids:              │
        │   Keep maximum score                  │
        │ • Sort by score (descending)          │
        │ • Result: ~10-20 unique documents    │
        └───────────────────┬───────────────────┘
                            │
        ┌───────────────────▼───────────────────┐
        │   STEP 4: LLM RERANKING               │
        │         (GPT-4o-mini)                 │
        ├───────────────────────────────────────┤
        │ Input:                                │
        │ • Query: REWRITTEN query text         │
        │   (captures full context)             │
        │ • Candidates: All merged docs         │
        │   (~10-20 documents)                  │
        │                                       │
        │ Process:                              │
        │ • Send to gpt-4o-mini                 │
        │ • System prompt: re-ranker            │
        │ • Get JSON response with ranking      │
        │                                       │
        │ Output:                               │
        │ • Reorder by LLM judgment             │
        │ • Select TOP-10                       │
        └───────────────────┬───────────────────┘
                            │
        ┌───────────────────▼───────────────────┐
        │   FINAL RESULT: TOP-10 DOCUMENTS     │
        │   Ready for submission                │
        └───────────────────────────────────────┘
```

**Key insight**: The **rewritten query** is used for the LLM reranking step (not the lastturn query), because the rewritten query captures the full conversational context, making it more effective for relevance judgment.

### 4.8 Hybrid Search (Experimental)

The `hybrid_search.py` module implements an alternative retrieval approach combining:

- **BM25 (Lexical)**: Token-matching via LangChain's `BM25Retriever` — weight: 0.3
- **FAISS (Semantic)**: Dense vector search via pre-built FAISS indexes — weight: 0.7
- **Score Fusion**: Weighted combination of normalized positional scores

This module can potentially replace the standard FAISS-only retrieval but is not used in the default test phase pipeline.

### 4.9 Collection Name Mapping

The test data uses various collection name formats. The config handles mapping:

| Input Collection Name | Mapped Corpus File | Index Folder |
|-----------------------|--------------------|--------------|
| `clapnq` | `clapnq.jsonl` | `clapnq/` |
| `fiqa` | `fiqa.jsonl` | `fiqa/` |
| `govt` | `govt.jsonl` | `govt/` |
| `ibmcloud` | `cloud.jsonl` | `cloud/` |
| `mt-rag-clapnq-elser-512-100-20240503` | `clapnq.jsonl` | `clapnq/` |
| `mt-rag-fiqa-beir-elser-512-100-20240501` | `fiqa.jsonl` | `fiqa/` |
| `mt-rag-govt-elser-512-100-20240611` | `govt.jsonl` | `govt/` |
| `mt-rag-ibmcloud-elser-512-100-20240502` | `cloud.jsonl` | `cloud/` |

---

## 5. Subtask C — Generation

> **Status: Placeholder — To be implemented. I will update later here...**

The `subtaskC/` folder is reserved for the generation subtask. Currently it only contains a `submission.jsonl` file. The generation subtask would involve producing answers given retrieved contexts, but implementation details will be added later.

---

## Appendix

### A. Scripts & Evaluation

| Script | Purpose |
|--------|---------|
| `scripts/conversations2retrieval.py` | Converts raw conversation JSON into BEIR-format queries/qrels (with turn controls: `-t` for turns to keep, `-q` for question-only mode) |
| `scripts/evaluation/run_retrieval_eval.py` | Computes NDCG@k and Recall@k using `pytrec_eval` |
| `scripts/evaluation/run_generation_eval.py` | Runs algorithmic + LLM-as-judge evaluation (ROUGE-L, BERTScore, RAGAS, IDK detection) |
| `scripts/evaluation/run_algorithmic.py` | Computes algorithmic metrics: Recall, ROUGE-L, BERTScore precision/recall, Extractiveness, Length |
| `scripts/evaluation/config.yaml` | Defines which algorithmic evaluators to run and their field mappings |
| `scripts/evaluation/format_checker.py` | Validates submission file format |

### B. Data Formats

**Corpus (JSONL)**:
```json
{"_id": "doc123", "title": "Document Title", "text": "Document content...", "url": "..."}
```

**Query Input (MTRAGEval format)**:
```json
{
  "conversation_id": "conv_001",
  "task_id": "conv_001<::>3",
  "Collection": "clapnq",
  "input": [
    {"speaker": "user", "text": "What is X?"},
    {"speaker": "agent", "text": "X is..."},
    {"speaker": "user", "text": "Tell me more about Y."}
  ]
}
```

**Output (MTRAGEval submission format)**:
```json
{
  "conversation_id": "conv_001",
  "task_id": "conv_001<::>3",
  "Collection": "clapnq",
  "input": [{"speaker": "user", "text": "Tell me more about Y."}],
  "contexts": [
    {"document_id": "doc456", "text": "Relevant passage...", "score": 0.892},
    {"document_id": "doc789", "text": "Another passage...", "score": 0.756}
  ]
}
```
