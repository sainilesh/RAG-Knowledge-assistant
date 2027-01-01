# Retrieval-Augmented Generation (RAG) Assistant

A Python retrieval-augmented generation project for answering questions over an organization's documents and code. The project combines vector and lexical retrieval, merges results, optionally reranks them, and sends selected context to a language model for answer generation.

> **Project status:** Working, with a web app, a terminal chat and benchmarks. See [Setup](#setup) and [Running](#running).

## Contents

- [What it does](#what-it-does)
- [Architecture](#architecture)
- [Ingestion and indexing](#ingestion-and-indexing)
- [Query and answer flow](#query-and-answer-flow)
- [Security](#security)
- [Observability and benchmarking](#observability-and-benchmarking)
- [Performance progression](#performance-progression)
- [Project structure](#project-structure)
- [Setup](#setup)
- [Configuration](#configuration)
- [Running](#running)
- [Known limitations and next steps](#known-limitations-and-next-steps)

## What it does

The assistant answers questions using indexed project or organizational knowledge. Its retrieval path is designed to combine semantic matching with exact-term matching, which helps with both natural-language questions and identifiers such as function names, configuration keys, and code symbols.

The project conversation establishes these capabilities and design elements:

- PDF, source-code, and diagram/document ingestion
- Chunking and incremental ingestion
- Dense retrieval through Pinecone and lexical retrieval through BM25
- Reciprocal Rank Fusion (RRF) to combine result lists
- Adaptive retrieval, including query expansion or multi-query retrieval when needed
- Optional reranking, with a skip path when it is not useful
- Conversation-aware query contextualization
- A query classifier that runs next to the first search, so it adds little waiting time
- Security checks for user queries and scanned content, with quarantine handling
- Answer generation from retrieved context, with Claude or Gemini
- Request-stage logging and a benchmark harness

## Architecture

```text
                         ┌─────────────────────────┐
                         │ User query + conversation│
                         └────────────┬────────────┘
                                      │
                           Query security guard
                                      │
                 Conversation contextualization (when needed)
                                      │
                    ┌─────────────────┴────────────────┐
                    │                                   │
          Query classifier                      Retrieval planning
          (one LLM request)                     (adaptive / multi-query)
                    │                                   │
                    │                      ┌────────────┴───────────┐
                    │                      │                        │
                    │                Pinecone dense              BM25 lexical
                    │                      └────────────┬───────────┘
                    │                                RRF merge
                    │                                    │
                    │                         Optional reranking
                    │                                    │
                    └──────────────────────► Context selection
                                                         │
                                              Model answer generation
                                                         │
                                                Answer + source context
```

The classifier returns a query type (`POLICY`, `CODE`, `INFRASTRUCTURE`, `GENERAL`, or `COMPARISON`), a department (`ENGINEERING`, `HR`, `FINANCE`, `PRODUCT`, `SALES`, or `GENERAL`), whether multiple sources may be needed, and search terms. It uses one model call, runs at the same time as the first search, and can be turned off with `RAG_ENABLE_CLASSIFICATION=false`.

## Ingestion and indexing

The ingestion side prepares source material for retrieval:

1. Read supported source files, including PDFs, code, and diagrams or diagram-oriented documents.
2. Extract text and useful source metadata.
3. Split content into chunks suitable for retrieval while retaining source references.
4. Create embeddings and index the dense representation in Pinecone.
5. Build or update the BM25 lexical index for keyword matching.

### Incremental ingestion

Incremental ingestion is intended to process changed or newly added content instead of rebuilding every index on every run. Keep stable document identifiers and source metadata so updates can replace or refresh the appropriate chunks and removals can be handled cleanly.

Supported file types, chunk sizes and ignored folders are defined in `Ingestion/code_processor.py` and `config.py`.

## Query and answer flow

1. **Guard the request.** Inspect the raw user query with the security layer.
2. **Use conversation context.** If a question depends on earlier turns, resolve it into a standalone retrieval query. A first-turn query can proceed without this step.
3. **Classify.** One model call assigns a query type, department and search terms, at the same time as the first search.
4. **Plan retrieval.** Run a direct query and, where the adaptive strategy calls for it, expanded or multiple queries.
5. **Retrieve in parallel styles.** Search Pinecone for semantic matches and BM25 for lexical matches.
6. **Fuse results.** Apply RRF to combine rankings from the retrieval methods and query variants.
7. **Rerank when useful.** Reranking is optional; the pipeline can skip it when the retrieval result is already strong or a rerank is not warranted.
8. **Build answer context.** Select the final chunks and preserve their source information.
9. **Generate the answer.** Send the question and selected evidence to the language model. The answer should be grounded in retrieved context and should say when the available context is insufficient.

The thresholds and counts are at the top of `chatbot.py`, and the prompts are in `prompts.py`.

## Security

Security checks are part of the described pipeline for both incoming queries and ingested content. The project conversation also describes quarantine handling for content that fails a scan. The intended boundary is:

- Check user input before it can influence retrieval or answer generation.
- Scan ingested content and keep rejected or suspicious material out of the searchable index by quarantining it.
- Keep security decisions observable without exposing secrets or unnecessarily logging sensitive user content.

The specific scanner, threat categories, quarantine storage, release process, and exact blocking rules are not specified here. Add those details once confirmed against the implementation.

## Observability and benchmarking

The query path records timing and retrieval information by stage. The benchmark output discussed in the project conversation includes request success and failure counts, latency percentiles, query counts, raw retrieved counts, expansion counts, rerank behavior, candidate counts, context counts, and retrieval overlap.

Useful measurements include:

- End-to-end latency: average, median, p50, p90, p95, p99, minimum, and maximum
- Successful, rate-limited, blocked, and otherwise failed requests
- Per-stage timings for security, contextualization, retrieval, classification, reranking, and generation
- Retrieval expansion, candidate and context counts, and overlap
- Rerank skip and execution counts

Use the benchmark to compare changes under the same query set and concurrency conditions. Do not treat a low latency result as a quality improvement unless answer quality and retrieval relevance are also checked.

## Performance progression

The conversation describes an iterative **Phase 0–3** optimization path. The phase labels below summarize that progression without inventing unrecorded phase-specific latency numbers.

| Phase | Focus | Outcome described |
| --- | --- | --- |
| **Phase 0** | Establish the baseline and expose pipeline-stage costs | Instrument the request path so slow stages can be identified. Exact baseline figures were not included in the available context. |
| **Phase 1** | Reduce unnecessary work in retrieval and answer preparation | Improve how much content is retrieved and passed downstream; exact implementation details and measurements need confirmation from the repository. |
| **Phase 2** | Add adaptive retrieval and conditional reranking | Expand retrieval when needed, merge candidates, and skip reranking when it adds no value. |
| **Phase 3** | Benchmark and tune the optimized path | A 20-request benchmark reported **20 successful requests**, **0 rate-limited**, average **3,811.87 ms**, median/p50 **3,565.84 ms**, p90 **5,294.08 ms**, p95 **6,934.38 ms**, and max **6,964.85 ms**. Retrieval expanded on 10 requests and reranking was skipped on all 20. |

These Phase 3 numbers are a recorded benchmark snapshot, not a service-level guarantee. The run reported a **10-second inter-request delay**, so it does not establish behavior for 20 simultaneous arrivals. A later discussion identifies bounded LLM concurrency and latency management as a possible next phase; this README treats that work as planned until verified in code.

## Project structure

```text
streamlit_app.py      Web app for Streamlit Community Cloud
server.py             The same chat as a FastAPI app with its own page
web/                  The page that server.py serves (HTML, CSS, JavaScript, no build step)
app.py, chat.py       Chat in the terminal
uploads.py            Private, in-memory index of a visitor's own files
sources.py            Source lists and usage limits for both web apps
llm.py                Creates the language models (Claude or Gemini)
chatbot.py            The pipeline: guard, retrieve, rerank, answer
vectorstore.py        Pinecone search and rank fusion
bm25.py               Keyword search
reranker.py           Cross-encoder reranking
query_generator.py    Extra search queries when the first search is weak
Ingestion/            Reads PDFs, diagrams and code into the indexes
security/             Checks for questions and for ingested content
benchmarks/           Benchmark questions and results
Dockerfile            Container for hosting the web app
```

## Setup

Needs Python 3.12, a Google Gemini API key (or a Claude API key) and a Pinecone index with 768 dimensions.

```bash
pip install -r requirements.txt
cp .env.example .env        # then fill in the keys
python -m security.security_index   # once: indexes the known attack patterns
python -m Ingestion.ingest          # indexes data/documents and data/codebases
```

## Configuration

Settings are environment variables, read from `.env` when it exists.

| Name | Purpose |
| --- | --- |
| `RAG_MODEL` | Language model, `gemini-3.5-flash-lite` by default. Names starting with `claude` use Anthropic, for example `claude-haiku-5-5` |
| `ANTHROPIC_API_KEY` | Needed for Claude models |
| `GOOGLE_API_KEY` | Needed for Gemini models |
| `PINECONE_API_KEY`, `PINECONE_INDEX` | Vector search |
| `SECURITY_*` | Security index, model and thresholds, see `security/security_config.py`. `SECURITY_MODEL` is `RAG_MODEL` unless set |
| `RAG_*` | Retrieval settings, see the top of `chatbot.py` |
| `WEB_QUESTIONS_PER_MINUTE` | Questions per visitor per minute (6) |
| `WEB_QUESTIONS_PER_DAY` | Questions per day from all visitors together (200) |
| `WEB_UPLOADS_PER_DAY` | Times per day that visitors can index their own files (60) |
| `WEB_THREADS` | Processor cores to use in the Streamlit app (2) |
| `WEB_QUESTIONS_AT_ONCE` | Questions answered at the same time (2) |

## Running

```bash
streamlit run streamlit_app.py      # web app on http://localhost:8501
uvicorn server:app --port 7860      # web app with its own page on http://localhost:7860
python app.py                       # chat in the terminal
python benchmark_rag.py             # speed benchmark
```

Or in a container. It needs about 1 GB of memory, and listens on `PORT` (7860 by default):

```bash
docker build -t rag-assistant .
docker run --env-file .env -p 7860:7860 rag-assistant
```

The container includes the keyword index `data/bm25_documents.pkl`, so ingest documents before building it.

## Visitors' own files

In the Streamlit app, visitors can ask about their own PDFs, text, code, zips or a public GitHub repository. `uploads.py` indexes these in memory for that visit only. They are never added to Pinecone or to the shared keyword index.

One visitor can index up to 300 passages at a time, with code first. Dependencies, lock files and files such as `.env` are skipped. Scanned PDFs have no text, so they can't be read.

## Hosting on Streamlit Community Cloud

1. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub and create an app from this repository.
2. Set the main file to `streamlit_app.py`. Under advanced settings, choose Python 3.12.
3. Paste the lines from `.streamlit/secrets.toml.example` into the Secrets box, with your keys filled in.
4. Deploy. The first start takes a few minutes, because it downloads the search models.

## Known limitations and next steps

- Lists that continue on the next page of a PDF can be answered incompletely.
- Older ingestion runs left copies of some passages in Pinecone, and they take up room in the context.
- The daily question limit is kept in memory, so it starts again when the app restarts.

## Contributing

Document the project’s preferred contribution workflow, formatting rules, and evaluation commands here once they are defined in the repository.

## License

Add the project’s license here. No license information was available in the supplied context.
