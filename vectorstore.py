from __future__ import annotations

import hashlib
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
from typing import List

from pinecone import Pinecone
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore

from config import PINECONE_API_KEY, INDEX_NAME
from logging_config import get_logger, timed_stage, log_metric

logger = get_logger("rag.vectorstore")

# BGE models are trained to have this in front of search queries, but not in
# front of the stored text, so existing vectors stay valid.
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-base-en-v1.5",
    query_encode_kwargs={"prompt": QUERY_INSTRUCTION},
)
pc = Pinecone(api_key=PINECONE_API_KEY)

RETRIEVAL_WORKERS = max(1, int(os.getenv("RAG_RETRIEVAL_WORKERS", "6")))


@lru_cache(maxsize=1)
def get_vectorstore():
    """Return one process-local PineconeVectorStore instance.

    Creating the wrapper repeatedly is unnecessary work on every retrieval.
    The underlying Pinecone service remains remote; this cache only reuses the
    LangChain vector-store client/wrapper.
    """
    logger.info("vectorstore_init index=%s", INDEX_NAME)
    return PineconeVectorStore(index_name=INDEX_NAME, embedding=embeddings)


def get_embeddings():
    return embeddings


def _document_id(document: Document) -> str:
    metadata = document.metadata
    value = metadata.get("chunk_id") or metadata.get("image_id") or metadata.get("document_id")
    if value:
        return str(value)
    return hashlib.sha256(document.page_content.encode("utf-8")).hexdigest()


def deduplicate_documents(documents: List[Document]) -> List[Document]:
    unique_documents = []
    seen = set()
    for document in documents:
        if not document.page_content.strip():
            continue
        doc_id = _document_id(document)
        if doc_id in seen:
            continue
        seen.add(doc_id)
        unique_documents.append(document)
    return unique_documents


def build_metadata_filter(codebase_ids=None, document_ids=None, content_type=None):
    conditions = []
    if codebase_ids:
        conditions.append({"codebase_id": {"$in": list(codebase_ids)}})
    if document_ids:
        conditions.append({"document_id": {"$in": list(document_ids)}})
    if content_type:
        conditions.append({"content_type": {"$eq": content_type}})
    if not conditions:
        return None
    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}


def reciprocal_rank_fusion(result_lists, k=60):
    scores = {}
    documents = {}
    for result_list in result_lists:
        for rank, document in enumerate(result_list, start=1):
            doc_id = _document_id(document)
            if doc_id not in scores:
                scores[doc_id] = 0.0
                documents[doc_id] = document
            scores[doc_id] += 1.0 / (k + rank)

    ranked_ids = sorted(scores, key=scores.get, reverse=True)
    ranked_documents = []
    for doc_id in ranked_ids:
        document = documents[doc_id]
        document.metadata["rrf_score"] = scores[doc_id]
        ranked_documents.append(document)
    return ranked_documents


def fuse(vector_documents, bm25_documents):
    """Merge both result lists, and note for each document where it was found."""
    vector_ids = {_document_id(document): rank for rank, document in enumerate(vector_documents, start=1)}
    bm25_ids = {_document_id(document): rank for rank, document in enumerate(bm25_documents, start=1)}
    overlap_ids = set(vector_ids) & set(bm25_ids)

    fused = reciprocal_rank_fusion([vector_documents, bm25_documents])

    # Preserve lightweight retrieval diagnostics for the adaptive quality gate.
    # These are metadata only; they do not affect RRF ordering.
    for document in fused:
        doc_id = _document_id(document)
        document.metadata["retrieval_vector_rank"] = vector_ids.get(doc_id)
        document.metadata["retrieval_bm25_rank"] = bm25_ids.get(doc_id)
        document.metadata["retrieval_overlap_count"] = len(overlap_ids)
    return fused


def hybrid_search(
    query: str,
    vector_k: int = 10,
    bm25_k: int = 10,
    codebase_ids=None,
    document_ids=None,
    content_type=None,
):
    from bm25 import bm25_search

    vectorstore = get_vectorstore()
    pinecone_filter = build_metadata_filter(
        codebase_ids=codebase_ids,
        document_ids=document_ids,
        content_type=content_type,
    )

    with timed_stage(logger, "pinecone_search", k=vector_k):
        vector_documents = vectorstore.similarity_search(
            query, k=vector_k, filter=pinecone_filter
        )
    log_metric(logger, "pinecone_result", count=len(vector_documents), k=vector_k)

    with timed_stage(logger, "bm25_search", k=bm25_k):
        bm25_documents = bm25_search(
            query,
            k=bm25_k,
            codebase_ids=codebase_ids,
            document_ids=document_ids,
            content_type=content_type,
        )
    log_metric(logger, "bm25_result", count=len(bm25_documents), k=bm25_k)

    with timed_stage(
        logger,
        "rrf_hybrid",
        vector_count=len(vector_documents),
        bm25_count=len(bm25_documents),
    ):
        fused = fuse(vector_documents, bm25_documents)

    top_score = float(fused[0].metadata.get("rrf_score", 0.0) or 0.0) if fused else 0.0
    log_metric(
        logger,
        "hybrid_result",
        count=len(fused),
        overlap_count=fused[0].metadata["retrieval_overlap_count"] if fused else 0,
        top_rrf_score=round(top_score, 6),
    )
    return fused


def retrieve_multi_query(
    queries: List[str],
    classification=None,
    codebase_ids=None,
    document_ids=None,
    content_type=None,
    vector_k: int = 10,
    bm25_k: int = 10,
    search=hybrid_search,
):
    queries = [str(q).strip() for q in queries if str(q).strip()]
    if not queries:
        return []

    worker_count = min(RETRIEVAL_WORKERS, len(queries))
    logger.info("multi_query_start query_count=%d workers=%d", len(queries), worker_count)

    results_by_index = [None] * len(queries)

    def search_one(index_query):
        index, query = index_query
        logger.info("multi_query_query_start query_index=%d query_chars=%d", index + 1, len(query))
        documents = search(
            query,
            vector_k=vector_k,
            bm25_k=bm25_k,
            codebase_ids=codebase_ids,
            document_ids=document_ids,
            content_type=content_type,
        )
        log_metric(logger, "multi_query_result", query_index=index + 1, count=len(documents))
        return index, documents

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        futures = [executor.submit(search_one, item) for item in enumerate(queries)]
        for future in as_completed(futures):
            index, documents = future.result()
            results_by_index[index] = documents

    all_result_lists = [documents for documents in results_by_index if documents is not None]
    with timed_stage(logger, "rrf_multi_query", result_lists=len(all_result_lists)):
        fused_documents = reciprocal_rank_fusion(all_result_lists)

    documents = deduplicate_documents(fused_documents)
    log_metric(
        logger,
        "multi_query_complete",
        query_count=len(queries),
        workers=worker_count,
        fused_count=len(fused_documents),
        deduplicated_count=len(documents),
    )
    return documents


def add_documents(documents: List[Document]):
    if not documents:
        return []
    vectorstore = get_vectorstore()
    documents = deduplicate_documents(documents)
    ids = [_document_id(document) for document in documents]
    print(f"[Pinecone] Adding {len(documents)} documents")
    return vectorstore.add_documents(documents=documents, ids=ids)


def delete_by_filter(metadata_filter: dict):
    vectorstore = get_vectorstore()
    print(f"[Pinecone] Deleting filter: {metadata_filter}")
    return vectorstore.delete(filter=metadata_filter)


def delete_by_ids(ids: List[str]):
    if not ids:
        return
    vectorstore = get_vectorstore()
    vectorstore.delete(ids=ids)
