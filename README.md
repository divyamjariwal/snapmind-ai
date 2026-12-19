# 📸 SnapMind AI

**An AI-powered Screenshot Knowledge Engine.**
Upload your screenshots, let AI read and understand them, and find any of them
later using plain natural language — "gate score", "docker error", "that CNN
notes screenshot", "medical report from last month".

---

## Table of Contents

- [Why SnapMind](#why-snapmind)
- [Key Features](#key-features)
- [How It Works](#how-it-works)
  - [1. Ingestion Pipeline](#1-ingestion-pipeline)
  - [2. Hybrid Semantic Representation](#2-hybrid-semantic-representation-hsr)
  - [3. The Three Search Engines](#3-the-three-search-engines)
- [Evaluation & Results](#evaluation--results)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Using the App](#using-the-app)
- [Command-Line Scripts](#command-line-scripts)
- [Configuration](#configuration)
- [Roadmap](#roadmap)

---

## Why SnapMind

Everyone has a folder full of screenshots that is impossible to search. The
filename is `Screenshot_2024-11-03_14-22-51.png` and the OS gallery only lets
you scroll.

SnapMind turns that pile into a **searchable knowledge base**:

1. Every screenshot is passed through OCR, image captioning, and an LLM that
   writes a structured description of what the screenshot actually *is*.
2. That understanding is embedded into a vector database.
3. You then search with natural language and get back ranked results with a
   full **explanation of why each result matched**.

It also ships as a **retrieval-methods playground** — the same query is run
through three different search engines (keyword, semantic, hybrid + reranker)
side by side so you can see exactly how each one behaves, with a live
evaluation dashboard on top.

---

## Key Features

### 🧠 AI Screenshot Understanding
- **OCR text extraction** with EasyOCR.
- **Visual captioning** with BLIP (`Salesforce/blip-image-captioning-base`) so
  image-only screenshots are still understood.
- **LLM analysis** with Groq (`openai/gpt-oss-120b`; override with `GROQ_MODEL`) that returns a
  **structured, schema-validated** description via a Pydantic output parser:
  `summary`, `application`, `document_type`, `topic`, `category`,
  `importance (1–10)`, `confidence (0–100)`, `keywords`, `tags`, and
  `action_items`.
- Constrained taxonomy — the LLM must pick **one** of 18 document types
  (`Code`, `PDF`, `Research Paper`, `Chat`, `Invoice`, `Resume`, `Terminal`, …)
  and **one** of 12 categories (`Finance`, `Programming`,
  `AI & Machine Learning`, `Medical`, `Documents`, `Entertainment`, …).

### 🔍 Three Search Engines, One Query
| Engine | Technique |
|--------|-----------|
| **OCR Keyword Search** | Pure BM25 (`rank-bm25`) over raw OCR text |
| **Semantic Search** | Dense vector similarity over ChromaDB embeddings |
| **SnapMind AI** | Hybrid dense + sparse retrieval → Reciprocal Rank Fusion → Cross-Encoder reranker |

### 🎯 Explainable Retrieval
Every result card shows **why** it was retrieved:
- Semantic **similarity %**
- LLM **confidence %**
- **Cross-encoder rerank score**
- Which fields matched (topic / keywords / summary)
- Expandable raw **OCR text** and **image caption**

### 📊 Live Evaluation Dashboard
- Dataset overview: total screenshots, categories, average confidence &
  importance, category distribution chart.
- Per-method **average search time**, **average results returned**,
  **search success rate**, and a **search-time distribution box plot**.
- A **method comparison table** showing the last query run through each engine.

### 📈 Offline Evaluation Harness
A reproducible, config-driven benchmark (`scripts/evaluate.py`) that runs baselines
and ablations through one in-memory pipeline and reports **P@K, Recall@K,
nDCG@K, Hit@K (K = 1, 3, 5, 10), MAP, MRR and R-Precision** via `ranx`, with
paired randomization tests (Holm-corrected), 95% bootstrap confidence
intervals, per-stage latency, TREC run files and a query-leakage audit.

### 🖥️ Streamlit UI
Single-page app with a hero section, dashboards, and four tabs:
**Upload · OCR Keyword Search · Semantic Search · SnapMind AI**. Batch upload
of `PNG / JPG / JPEG / WEBP` with a progress bar.

---

## How It Works

### 1. Ingestion Pipeline

When you upload a screenshot (`backend/services/upload_service.py`):

```
Screenshot
   │
   ▼
[1] ImageLoader      → saved to data/screenshots/<uuid>.<ext>
   │
   ▼
[2] OCRProcessor     → EasyOCR extracts on-screen text
   │
   ▼
[3] ImageCaptioner   → BLIP generates a visual caption
   │
   ▼
[4] ScreenshotAnalyzer → Groq LLM + Pydantic parser produce structured metadata
   │                      (summary, application, document_type, topic, category,
   │                       importance, confidence, keywords, tags, action_items)
   ▼
[5] MetadataManager  → writes data/metadata/<uuid>.json  +  builds the
   │                    Hybrid Semantic Representation (HSR) text block
   ▼
[6] IndexingService  → embeds the HSR and upserts it into ChromaDB
```

### 2. Hybrid Semantic Representation (HSR)

Instead of embedding raw OCR text (noisy) or only the LLM summary (lossy),
SnapMind embeds a **structured composite document** that fuses everything the
system knows about a screenshot:

```
APPLICATION:     VS Code
DOCUMENT TYPE:   Code
TOPIC:           Python exception handling
CATEGORY:        Programming
SUMMARY:         A VS Code editor showing a traceback for a KeyError...
KEYWORDS:        traceback, keyerror, debugging, python, exception
TAGS:            vscode, error, stacktrace
IMPORTANCE:      6/10
CONFIDENCE:      88%
OCR TEXT:        <full extracted text>
IMAGE CAPTION:   a screenshot of a computer screen with code on it
```

This single block is what gets embedded and BM25-indexed, which is why
semantic recall is high even for vague queries.

### 3. The Three Search Engines

#### 🔤 OCR Keyword Search — `OCRSearchService`
Pure lexical search. `BM25Okapi` is built over the tokenised, lowercased OCR
text of every screenshot; the query is tokenised the same way and scored.
Fast, zero ML at query time, but blind to synonyms and paraphrase.

#### 🧠 Semantic Search — `SemanticSearchService`
Dense retrieval only. The query is embedded with
`sentence-transformers/all-MiniLM-L6-v2` and matched against the HSR
embeddings in ChromaDB. Cosine distance is converted to a **similarity %**
(`100 / (1 + distance)`), and results below a **45%** threshold are dropped.
No reranking, no query rewriting — this is the "clean" semantic baseline.

#### 🚀 SnapMind AI — `SearchService` (the full pipeline)

```
query
  │
  ├──────────────► Dense retrieval  (ChromaDB, top candidate_k)
  │
  ├──────────────► Sparse retrieval (BM25,     top candidate_k)
  │                         │
  ▼                         ▼
  Reciprocal Rank Fusion  (RRF, k = 60)   →  merged candidate list
                            │
                            ▼
  Cross-Encoder reranker  (BAAI/bge-reranker-base)
   scores (query, full-document) pairs including summary, category,
   document type, tags, OCR text and image caption
                            │
                            ▼
  sort by (rerank_score, similarity)  →  top-k results
```

`candidate_k = max(k * 4, 20)`, so a request for 5 results reranks at least 20
candidates. Also included in the codebase is a Groq-backed **`QueryExpander`**
(`backend/llm/query_expander.py`) that expands a query with synonyms, related
concepts and domain keywords — handy for experimenting with recall.

---

## Evaluation & Results

Results on **SnapMind-Bench**: 240 personal screenshots, 462 known-item queries
(one keyword-style and one descriptive query per screenshot) written by a
vision-language model from the screenshot image alone, with no access to any
indexed text. Exact-duplicate screenshots count as relevant. Queries are split
per screenshot into **dev** (94, used only to tune QA-RRF) and **test** (368,
reported below). Significance: paired randomization test, Holm-corrected.

| System | nDCG@10 | MRR | Recall@5 | Hit@1 | Median latency (CPU) |
|---|:-:|:-:|:-:|:-:|:-:|
| BM25 (OCR text) | 0.564 † | 0.540 | 0.609 | 0.481 | <1 ms |
| CLIP (image) | 0.751 † | 0.708 | 0.833 | 0.606 | – |
| BM25 (HSR) | 0.801 † | 0.776 | 0.857 | 0.707 | <1 ms |
| Dense (HSR) | 0.825 | 0.793 | 0.887 | 0.707 | 14 ms |
| Hybrid RRF | 0.836 | 0.807 | 0.897 | 0.726 | 14 ms |
| **QA-RRF, no reranker** | **0.835** | **0.808** | **0.895** | **0.731** | **15 ms** |
| Dense + Rerank | 0.838 | 0.811 | 0.875 | 0.742 | ~9 s |
| SnapMind (QA-RRF + Rerank) | 0.837 | 0.807 | 0.883 | 0.736 | 9.4 s |

† significantly worse than SnapMind (p < 0.05).

**Takeaways**

- **The representation matters most.** Indexing the Hybrid Semantic
  Representation instead of raw OCR text raises BM25 from 0.564 to 0.801
  nDCG@10. Every single source alone (OCR, caption, LLM metadata) is
  significantly worse than the combination; the caption adds the least.
- **Strong text retrievers tie.** Over the HSR, dense, hybrid RRF, QA-RRF and
  reranked systems are statistically indistinguishable.
- **Skip the reranker on CPU.** QA-RRF without the cross-encoder gives the same
  quality about 600× faster (15 ms vs 9.4 s per query).
- QA-RRF shifts weight towards BM25 for keyword queries (mean α 0.65) and
  towards dense retrieval for descriptive ones (0.45).

Full reports (all metrics, confidence intervals, per-query-type results,
ablations, latency and memory) are written to `results/<name>/report.md` by the
scripts below. The query-vs-metadata leakage audit
(`python scripts/evaluate.py --audit-leakage`) is included because the original
query set leaked the indexed LLM keywords.

<p align="center">
  <img src="assets/latency_scaling.png" alt="Query latency vs corpus size" width="75%">
</p>

### Dataset composition

SnapMind-Bench spans 12 categories:

<p align="center">
  <img src="assets/dataset_distribution.png" alt="Screenshot dataset category distribution" width="80%">
</p>

> The dataset itself (personal screenshots + generated metadata) is **not**
> committed to this repo — see [Getting Started](#getting-started) to build
> your own.

---

## Tech Stack

| Layer | Tools |
|-------|-------|
| **UI** | Streamlit, Plotly |
| **Orchestration** | LangChain (`langchain`, `langchain-core`, `langchain-groq`, `langchain-chroma`, `langchain-huggingface`) |
| **LLM** | Groq — `openai/gpt-oss-120b` (default; `llama-3.3-70b-versatile` was used before Groq retired it) |
| **OCR** | EasyOCR |
| **Image captioning** | BLIP (`transformers`, `torch`) |
| **Embeddings** | `sentence-transformers/all-MiniLM-L6-v2` |
| **Vector DB** | ChromaDB (persistent, local) |
| **Sparse retrieval** | `rank-bm25` (BM25Okapi) |
| **Reranking** | `sentence-transformers` CrossEncoder — `BAAI/bge-reranker-base` |
| **Schema / validation** | Pydantic v2 |
| **Testing** | pytest |

---

## Project Structure

```
snapmind-ai/
├── app.py                          # Streamlit entrypoint
├── scripts/                        # Command-line tools (run from the project root)
│   ├── index_screenshots.py        # Bulk (re)index data/metadata → ChromaDB
│   ├── annotate_queries.py         # Streamlit tool for writing evaluation queries
│   ├── build_query_set.py          # annotations/ → eval_queries_snapmind.json
│   ├── ingest_vidore.py            # Download + process a ViDoRe subset
│   ├── evaluate.py                 # Run an evaluation suite → results/<name>/
│   ├── tune.py                     # Tune QA-RRF on the dev split
│   ├── cost_report.py              # Indexing time, memory, latency vs corpus size
│   ├── paper_tables.py             # LaTeX/Markdown tables for the paper
│   └── make_figures.py             # Category-distribution chart
├── legacy/                         # Original (leaky) query generator, kept for reference
│
├── config/
│   └── settings.py                 # Project paths & constants
│
├── backend/
│   ├── ingestion/
│   │   ├── image_loader.py         # Validate + store uploads
│   │   ├── ocr.py                  # EasyOCR wrapper
│   │   └── image_caption.py        # BLIP wrapper
│   ├── llm/
│   │   ├── groq_client.py          # ChatGroq factory
│   │   ├── output_schema.py        # ScreenshotMetadata (Pydantic)
│   │   ├── prompt_templates.py     # Analyzer prompt + parser
│   │   ├── screenshot_analyzer.py  # OCR + caption → structured metadata
│   │   └── query_expander.py       # LLM query expansion (optional)
│   ├── embeddings/
│   │   └── embedding_manager.py    # HuggingFace MiniLM embeddings
│   ├── vectordb/
│   │   └── chroma_manager.py       # Add / similarity-search ChromaDB
│   ├── retrieval/
│   │   ├── bm25_retriever.py       # Sparse retrieval over OCR text
│   │   ├── semantic_retriever.py   # Dense retrieval + threshold filter
│   │   ├── rank_fusion.py          # RRF, weighted RRF and QA-RRF
│   │   ├── reranker.py             # Cross-Encoder reranker
│   │   └── retriever.py            # Dense + sparse + RRF
│   ├── services/
│   │   ├── upload_service.py       # Full ingestion pipeline
│   │   ├── indexing_service.py     # index_single / index_all
│   │   ├── ocr_search_service.py   # BM25 search
│   │   ├── semantic_search_service.py
│   │   └── snapmind_search_service.py   # Hybrid + rerank search
│   ├── evaluation/
│   │   ├── corpus.py               # Loads metadata, composes OCR / caption / LLM fields
│   │   ├── queries.py              # Query sets (graded labels, dev/test split)
│   │   ├── pipeline.py             # Configurable BM25 / dense / RRF / QA-RRF / rerank
│   │   ├── experiments.py          # Baseline + ablation suites
│   │   ├── metrics.py              # ranx metrics, significance tests, bootstrap CIs
│   │   ├── leakage.py              # Query-vs-metadata leakage audit
│   │   └── evaluator.py            # Runs a suite, writes results/<name>/report.md
│   └── utils/
│       ├── metadata_manager.py     # Writes metadata JSON + HSR
│       ├── result_formatter.py     # Normalises results for the UI
│       ├── evaluation_logger.py    # Appends every search to evaluation.csv
│       └── timer.py                # Search-time stopwatch
│
├── frontend/
│   ├── home.py                     # Page layout: hero, dashboards, tabs
│   ├── styles/style.css
│   ├── components/                 # hero, dashboard, evaluation_dashboard,
│   │                               # comparison_table, search_panel,
│   │                               # ocr_search_panel, result_card, css_loader
│   └── pages/                      # upload / ocr / semantic / snapmind pages
│
├── assets/                         # Charts used in this README
├── data/                           # (git-ignored) screenshots, metadata, chroma_db
├── requirements.txt
└── .env.example
```

---

## Getting Started

### Prerequisites
- **Python 3.11+** (developed on 3.13)
- A free **Groq API key** → <https://console.groq.com/keys>
- ~2 GB disk for the first run (BLIP, MiniLM and the reranker download on first use)

### 1. Clone & create a virtual environment

```bash
git clone https://github.com/<your-username>/snapmind-ai.git
cd snapmind-ai

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

> `requirements.txt` is a fully pinned lockfile of the reference environment.
> For a lighter install you can start from the core packages:
> `streamlit langchain langchain-groq langchain-chroma langchain-huggingface
> chromadb sentence-transformers transformers torch easyocr rank-bm25
> pydantic python-dotenv plotly pandas pillow`.

### 3. Configure your API key

```bash
cp .env.example .env      # Windows: copy .env.example .env
```

Then edit `.env`:

```
GROQ_API_KEY=your_groq_api_key_here
```

### 4. Run the app

```bash
streamlit run app.py
```

Open <http://localhost:8501>, go to the **Upload** tab, and drop in some
screenshots. Each upload runs the full pipeline and is indexed immediately, so
you can search it right away from the other tabs.

### 5. (Optional) Rebuild the index / run the benchmark

Once you have screenshots ingested:

```bash
python scripts/index_screenshots.py           # rebuild ChromaDB from data/metadata/
streamlit run scripts/annotate_queries.py     # write evaluation queries
python scripts/build_query_set.py             # -> eval_queries_snapmind.json
python scripts/evaluate.py --suite baselines  # writes results/<name>/report.md
```

---

## Using the App

| Tab | What it does |
|-----|--------------|
| **📤 Upload** | Batch-upload `PNG/JPG/JPEG/WEBP`. Runs OCR → caption → LLM analysis → indexing with a progress bar. |
| **🔤 OCR Keyword Search** | BM25 over raw OCR text. Best for exact strings you remember seeing. |
| **🧠 Semantic Search** | Dense vector search with a 45% similarity floor. Best for "the vibe" of a screenshot. |
| **🚀 SnapMind AI** | Full hybrid pipeline with fusion + cross-encoder reranking and explainable result cards. |

Above the tabs, the **Dashboard** and **Evaluation Dashboard** update as you
search — every query is logged to `evaluation.csv` and visualised
(latency, results returned, success rate, distribution), and the
**Method Comparison** table at the bottom shows the last query per engine.

---

## Command-Line Scripts

| Script | Purpose |
|--------|---------|
| `python scripts/index_screenshots.py` | Wipe and rebuild the ChromaDB index from every file in `data/metadata/`. |
| `python scripts/evaluate.py --suite baselines\|ablation-fields\|ablation-pipeline\|rerank-tradeoff\|all` | Run an experiment suite on the test split and write `results/<name>/report.md`, `metrics.csv`, per-query scores and TREC run files. `--split dev` for tuning, `--audit-leakage` for the leakage audit. |
| `streamlit run scripts/annotate_queries.py` | Write evaluation queries (keyword + descriptive) while seeing only the screenshot. |
| `python scripts/build_query_set.py` | Merge `annotations/queries_*.json` into `eval_queries_snapmind.json` (dev/test split per screenshot; `--duplicates` marks exact duplicates as relevant). |
| `python scripts/ingest_vidore.py --limit 500` | Download a ViDoRe subset (default InfoVQA) and run it through OCR → caption → LLM; writes `eval_queries_infovqa.json`. Resumable. |
| `python scripts/tune.py` | Grid-search QA-RRF (τ, α range) on the **dev** split and save `config/tuned_params.json`, used by every QA-RRF system. |
| `python scripts/cost_report.py` | Computational-cost report: per-stage indexing time and LLM tokens, peak RAM and disk size per model, query latency vs corpus size (chart in `assets/latency_scaling.png`). |
| `python scripts/paper_tables.py` | Build the paper's LaTeX + Markdown tables from `results/final_*` and `results/cost`. |
| `python scripts/make_figures.py` | Render the category-distribution bar chart. |

---

## Configuration

| Setting | Where | Default |
|---------|-------|---------|
| `GROQ_API_KEY` | `.env` | — (required) |
| LLM model | `backend/llm/groq_client.py` | `openai/gpt-oss-120b` (or `GROQ_MODEL` in `.env`), `temperature=0` |
| Embedding model | `backend/embeddings/embedding_manager.py` | `all-MiniLM-L6-v2` |
| Reranker model | `backend/retrieval/reranker.py` | `BAAI/bge-reranker-base` |
| Semantic similarity floor | `backend/retrieval/semantic_retriever.py` | `45` |
| RRF constant `k` | `backend/retrieval/rank_fusion.py` | `60` |
| Rerank candidate pool | `backend/services/snapmind_search_service.py` | `max(k * 4, 20)` |
| Project paths | `config/settings.py` | `data/`, `assets/`, … |

---

## Roadmap

- [ ] Wire `QueryExpander` into the SnapMind pipeline as a toggle
- [ ] Incremental indexing (avoid full ChromaDB rebuild on every upload)
- [ ] Per-category / per-date search filters
- [ ] Duplicate / near-duplicate screenshot detection
- [ ] Dockerfile + one-command deploy
- [ ] Swap EasyOCR for an optional cloud OCR backend

---

## License

Released under the MIT License — see [`LICENSE`](LICENSE).

---

<p align="center"><i>Built with LangChain, Groq, ChromaDB and Streamlit.</i></p>
