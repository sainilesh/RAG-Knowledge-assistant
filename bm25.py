from __future__ import annotations

import pickle
import re
from pathlib import Path
from typing import Callable, Iterable

from rank_bm25 import BM25Okapi
from logging_config import get_logger, timed_stage, log_metric

logger = get_logger("rag.bm25")


# ============================================================
# Storage
# ============================================================

BM25_DOCUMENTS_PATH = Path(
    "data/bm25_documents.pkl"
)

LEGACY_DOCUMENTS_PATH = Path(
    "data/chunks.pkl"
)


# ============================================================
# Tokenizer
# ============================================================

def tokenize(text: str) -> list[str]:
    """
    Tokenizer designed to preserve useful code identifiers.

    Examples:

        UserService
        getUserById
        JWT_SECRET
        /api/users
        create_user
    """

    # Split camelCase/PascalCase boundaries.
    text = re.sub(
        r"([a-z0-9])([A-Z])",
        r"\1 \2",
        text,
    )

    # Preserve identifiers, numbers and paths reasonably well.
    return re.findall(
        r"[A-Za-z_][A-Za-z0-9_]*|"
        r"\d+(?:\.\d+)*",
        text.lower(),
    )


# ============================================================
# Document loading
# ============================================================

def load_documents() -> list:

    if BM25_DOCUMENTS_PATH.exists():

        with open(
            BM25_DOCUMENTS_PATH,
            "rb",
        ) as f:
            return pickle.load(f)

    # Backwards compatibility with your old system.
    if LEGACY_DOCUMENTS_PATH.exists():

        print(
            "[BM25] Loading legacy "
            "data/chunks.pkl"
        )

        with open(
            LEGACY_DOCUMENTS_PATH,
            "rb",
        ) as f:
            documents = pickle.load(f)

        return documents

    return []


def save_documents(
    documents: list,
) -> None:

    BM25_DOCUMENTS_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        BM25_DOCUMENTS_PATH,
        "wb",
    ) as f:
        pickle.dump(
            documents,
            f,
        )


# ============================================================
# Stable document ID
# ============================================================

def document_id(document) -> str:

    metadata = document.metadata

    return (
        metadata.get("chunk_id")
        or metadata.get("image_id")
        or metadata.get("document_id")
        or metadata.get("source")
        or document.page_content
    )


# ============================================================
# BM25 state
# ============================================================

documents = load_documents()

bm25 = None


def rebuild_index(
    new_documents: list | None = None,
) -> None:

    global documents
    global bm25

    if new_documents is not None:
        documents = new_documents

    if not documents:

        bm25 = None

        return

    tokenized_documents = [
        tokenize(
            document.page_content
        )
        for document in documents
    ]

    bm25 = BM25Okapi(
        tokenized_documents
    )


# Build on module import.
rebuild_index()


# ============================================================
# Filtering
# ============================================================

def _matches_filter(
    document,
    codebase_ids=None,
    document_ids=None,
    content_type=None,
) -> bool:

    metadata = document.metadata

    # Defense in depth: BM25 must never retrieve a chunk that has not
    # explicitly passed the security pipeline.
    if metadata.get("security_status") != "safe":
        return False

    # --------------------------------------------------------
    # Codebase filter
    # --------------------------------------------------------

    if codebase_ids:

        if metadata.get(
            "codebase_id"
        ) not in codebase_ids:

            return False

    # --------------------------------------------------------
    # Document filter
    # --------------------------------------------------------

    if document_ids:

        if metadata.get(
            "document_id"
        ) not in document_ids:

            return False

    # --------------------------------------------------------
    # Content type filter
    # --------------------------------------------------------

    if content_type:

        if metadata.get(
            "content_type"
        ) != content_type:

            return False

    return True


# ============================================================
# BM25 search
# ============================================================

def bm25_search(
    query: str,
    k: int = 10,
    codebase_ids=None,
    document_ids=None,
    content_type=None,
):

    if bm25 is None or not documents:
        return []

    tokenized_query = tokenize(
        query
    )

    with timed_stage(logger, "bm25_score_all_documents", document_count=len(documents)):
        scores = bm25.get_scores(
            tokenized_query
        )

    candidate_indexes = []

    for index, document in enumerate(
        documents
    ):

        if not _matches_filter(
            document,
            codebase_ids=codebase_ids,
            document_ids=document_ids,
            content_type=content_type,
        ):
            continue

        candidate_indexes.append(
            index
        )

    with timed_stage(logger, "bm25_sort_candidates", candidate_count=len(candidate_indexes)):
        candidate_indexes.sort(
            key=lambda index: scores[index],
            reverse=True,
        )

    results = []

    for index in candidate_indexes[:k]:

        document = documents[index]

        document.metadata[
            "bm25_score"
        ] = float(
            scores[index]
        )

        results.append(
            document
        )

    log_metric(
        logger,
        "bm25_result",
        document_count=len(documents),
        matching_documents=len(candidate_indexes),
        returned=len(results),
    )
    return results


# ============================================================
# Document mutation helpers
# ============================================================

def remove_documents(
    predicate: Callable,
) -> list:

    """
    Remove documents satisfying predicate.

    Returns the removed documents.
    """

    global documents

    removed = []

    remaining = []

    for document in documents:

        if predicate(document):
            removed.append(document)
        else:
            remaining.append(document)

    documents = remaining

    return removed


def add_documents(
    new_documents: Iterable,
) -> None:

    global documents

    unsafe_documents = [
        document
        for document in new_documents
        if document.metadata.get("security_status") != "safe"
    ]

    if unsafe_documents:
        raise ValueError(
            "Refusing to add documents to BM25 before security scanning."
        )

    existing_ids = {
        document_id(doc)
        for doc in documents
    }

    for document in new_documents:

        doc_id = document_id(
            document
        )

        # Replace same vector/document ID.
        documents = [
            existing
            for existing in documents
            if document_id(existing) != doc_id
        ]

        documents.append(
            document
        )


def persist_and_rebuild() -> None:

    save_documents(
        documents
    )

    rebuild_index()