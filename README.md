# Retrieval-Augmented Generation (RAG) Assistant

A Python retrieval-augmented generation project for answering questions over an organization's documents and code. The project combines vector and lexical retrieval, merges results, optionally reranks them, and sends selected context to Gemini for answer generation.

> **Project status:** The core RAG path and Phase 3 retrieval/latency work are described as implemented in the project conversation. Features explicitly marked **Planned** are architecture recommendations, not claims about the current code. Repository-specific setup details are not available here and are left as placeholders.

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
- A deterministic query classifier that avoids a classification LLM call
- Security checks for user queries and scanned content, with quarantine handling
- Gemini-based answer generation from retrieved context
- Request-stage logging and a benchmark harness

This README does not assume a web framework, endpoint, exact dependency set, or configuration variable names because those details were not available in the project files supplied for this README.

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
          Deterministic classifier              Retrieval planning
          (no LLM request)                      (adaptive / multi-query)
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
                                              Gemini answer generation
                                                         │
                                                Answer + source context
```

The classifier returns a query type (`POLICY`, `CODE`, `INFRASTRUCTURE`, `GENERAL`, or `COMPARISON`), a department (`ENGINEERING`, `HR`, `FINANCE`, `PRODUCT`, `SALES`, or `GENERAL`), whether multiple sources may be needed, and search terms. This preserves a structured classification interface without paying for a separate LLM classification call.

## Ingestion and indexing

The ingestion side prepares source material for retrieval:

1. Read supported source files, including PDFs, code, and diagrams or diagram-oriented documents.
2. Extract text and useful source metadata.
3. Split content into chunks suitable for retrieval while retaining source references.
4. Create embeddings and index the dense representation in Pinecone.
5. Build or update the BM25 lexical index for keyword matching.

### Incremental ingestion

Incremental ingestion is intended to process changed or newly added content instead of rebuilding every index on every run. Keep stable document identifiers and source metadata so updates can replace or refresh the appropriate chunks and removals can be handled cleanly.

**Repository-specific behavior to document:** supported file extensions, diagram extraction method, chunk size and overlap, metadata schema, change detection strategy, deletion behavior, and the command used to ingest. These were not available in the supplied project context.

## Query and answer flow

1. **Guard the request.** Inspect the raw user query with the security layer.
2. **Use conversation context.** If a question depends on earlier turns, resolve it into a standalone retrieval query. A first-turn query can proceed without this step.
3. **Classify deterministically.** Apply local rules to assign query type, department, search terms, and likely source breadth. No LLM is needed for this classification.
4. **Plan retrieval.** Run a direct query and, where the adaptive strategy calls for it, expanded or multiple queries.
5. **Retrieve in parallel styles.** Search Pinecone for semantic matches and BM25 for lexical matches.
6. **Fuse results.** Apply RRF to combine rankings from the retrieval methods and query variants.
7. **Rerank when useful.** Reranking is optional; the pipeline can skip it when the retrieval result is already strong or a rerank is not warranted.
8. **Build answer context.** Select the final chunks and preserve their source information.
9. **Generate the answer.** Send the question and selected evidence to Gemini. The answer should be grounded in retrieved context and should say when the available context is insufficient.

The exact thresholds, retrieval counts, prompt text, and reranker implementation should be filled in from the repository rather than inferred.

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

The repository layout was not available when this README was written. Replace this outline with the actual paths:

```text
<project-root>/
├── <ingestion module(s)>
├── <chunking and indexing module(s)>
├── <retrieval and reranking module(s)>
├── <classifier and security module(s)>
├── <answer generation / orchestration module(s)>
├── <benchmark or evaluation module(s)>
└── README.md
```

## Setup

Project-specific install and run commands were not present in the supplied conversation, so they are intentionally not guessed.

1. Clone or open this repository.
2. Use the Python version and dependency manager declared by the project (for example, its packaging or requirements files).
3. Configure credentials and service settings using the project’s documented configuration mechanism.
4. Provision the Pinecone index and any required embedding and Gemini access.
5. Run the repository’s ingestion command to index source material.
6. Start the application using its actual entry point.

Fill in before publishing:

```text
Python version:       <from project metadata>
Install command:      <from project metadata>
Ingestion command:    <actual command>
Application command:  <actual command>
Benchmark command:    <actual command>
```

## Configuration

Do not commit provider credentials or other secrets. Document the exact names and locations from the project’s configuration files or sample environment file.

| Setting | Purpose | Project-specific name |
| --- | --- | --- |
| Gemini credentials and model | Answer generation | `<confirm in configuration>` |
| Pinecone credentials, index, and namespace | Dense vector retrieval | `<confirm in configuration>` |
| Embedding model | Vector creation | `<confirm in configuration>` |
| BM25 corpus or persistence settings | Lexical retrieval | `<confirm in configuration>` |
| Security scanner settings | Query and ingestion checks | `<confirm in configuration>` |
| Retrieval and reranking thresholds | Adaptive pipeline behavior | `<confirm in configuration>` |

## Running

The exact commands depend on the project’s entry points. Add confirmed examples here, such as:

```bash
# Replace placeholders with commands defined by this repository.
<install dependencies>
<ingest documents>
<start application>
<run benchmark>
```

No API route or endpoint is documented here because none was established in the available project details.

## Known limitations and next steps

### Confirmed limits of the available project description

- The actual repository files were not available during README creation, so module names, install steps, and config keys remain placeholders.
- The Phase 3 benchmark used inter-request spacing and does not measure a burst of simultaneous users.
- The benchmark snapshot reports latency and pipeline counts, but no answer-quality score or ground-truth retrieval metric was provided.

### Planned or to verify

- Confirm that all listed ingestion formats and quarantine behavior are implemented in the current branch.
- Document concrete setup commands, dependency versions, config names, and repository layout.
- Add quality evaluation alongside latency benchmarks.
- Evaluate a bounded LLM request scheduler for burst traffic, using provider limits and queue behavior measured in the deployment environment.
- Add deployment, scaling, retention, and access-control guidance when those decisions are implemented.

## Contributing

Document the project’s preferred contribution workflow, formatting rules, and evaluation commands here once they are defined in the repository.

## License

Add the project’s license here. No license information was available in the supplied context.
