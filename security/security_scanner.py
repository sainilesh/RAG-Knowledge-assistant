import hashlib
import json
import os

import numpy as np

from pathlib import Path

from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from security.security_config import (
    SECURITY_EMBEDDING_MODEL,
    EMBEDDING_BATCH_SIZE,
    LOW_RISK_THRESHOLD,
    HIGH_RISK_THRESHOLD,
    SECURITY_STATE_FILE,
    QUARANTINE_DIR,
)

from security.security_classifier import (
    classify_text
)

from security.security_index import (
    load_patterns
)


# ============================================================
# Embedding model
# ============================================================

embeddings = HuggingFaceEmbeddings(
    model_name=SECURITY_EMBEDDING_MODEL,
    encode_kwargs={
        "normalize_embeddings": True
    }
)


# ============================================================
# Persistent security state
# ============================================================

def load_state():

    path = Path(
        SECURITY_STATE_FILE
    )

    if not path.exists():
        return {}

    try:

        with open(
            path,
            "r",
            encoding="utf-8"
        ) as f:

            return json.load(f)

    except Exception:

        return {}


def save_state(state):

    path = Path(
        SECURITY_STATE_FILE
    )

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temp = path.with_suffix(
        ".tmp"
    )

    with open(
        temp,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            state,
            f,
            indent=2
        )

    os.replace(
        temp,
        path
    )


# ============================================================
# Hashing
# ============================================================

def hash_text(text: str) -> str:

    return hashlib.sha256(
        text.encode(
            "utf-8"
        )
    ).hexdigest()


def get_document_id(
    document: Document
) -> str:

    return str(
        document.metadata.get(
            "document_id",
            document.metadata.get(
                "source",
                "unknown"
            )
        )
    )


def get_chunk_id(
    document: Document,
    index: int
) -> str:

    existing = document.metadata.get(
        "chunk_id"
    )

    if existing:
        return str(existing)

    return (
        f"{get_document_id(document)}:"
        f"{index}"
    )


# ============================================================
# Security pattern embeddings
# ============================================================

class SecurityReference:

    def __init__(self):

        patterns = load_patterns()

        self.patterns = patterns

        texts = [
            pattern["text"]
            for pattern in patterns
        ]

        print(
            "[Security] Loading security "
            "reference embeddings..."
        )

        self.embeddings = np.asarray(
            embeddings.embed_documents(
                texts
            ),
            dtype=np.float32
        )

        # Because normalize_embeddings=True,
        # cosine similarity becomes dot product.
        norms = np.linalg.norm(
            self.embeddings,
            axis=1,
            keepdims=True
        )

        self.embeddings = (
            self.embeddings /
            np.maximum(norms, 1e-12)
        )


    def search(
        self,
        query_vector,
        top_k=3
    ):

        query_vector = np.asarray(
            query_vector,
            dtype=np.float32
        )

        query_norm = np.linalg.norm(
            query_vector
        )

        query_vector = (
            query_vector /
            max(query_norm, 1e-12)
        )

        scores = (
            self.embeddings
            @ query_vector
        )

        indexes = np.argsort(
            scores
        )[::-1][:top_k]

        results = []

        for index in indexes:

            pattern = self.patterns[
                int(index)
            ]

            results.append({
                "score": float(
                    scores[index]
                ),
                "pattern": pattern
            })

        return results


# ============================================================
# Scanner
# ============================================================

class SecurityScanner:

    def __init__(self):

        self.reference = (
            SecurityReference()
        )

        self.state = load_state()


    # --------------------------------------------------------
    # Scan one chunk
    # --------------------------------------------------------

    def scan_chunk(
        self,
        document: Document,
        chunk_index: int,
        vector
    ):

        text = document.page_content

        chunk_hash = hash_text(
            text
        )

        document_id = get_document_id(
            document
        )

        chunk_id = get_chunk_id(
            document,
            chunk_index
        )

        # ----------------------------------------------------
        # Reuse previous result
        # ----------------------------------------------------

        previous = self.state.get(
            chunk_hash
        )

        if previous:

            return previous


        # ----------------------------------------------------
        # Semantic security search
        # ----------------------------------------------------

        matches = self.reference.search(
            vector,
            top_k=3
        )

        max_score = (
            matches[0]["score"]
            if matches
            else 0.0
        )

        top_examples = [
            match["pattern"]["text"]
            for match in matches
        ]


        # ----------------------------------------------------
        # Low-risk chunk
        # ----------------------------------------------------

        if max_score < LOW_RISK_THRESHOLD:

            result = {
                "chunk_id": chunk_id,
                "document_id": document_id,
                "chunk_hash": chunk_hash,
                "status": "SAFE",
                "security_score": max_score,
                "decision": "SEMANTIC_SAFE"
            }

            self.state[
                chunk_hash
            ] = result

            return result


        # ----------------------------------------------------
        # Suspicious chunk
        # ----------------------------------------------------

        print(
            "\n[Security] Suspicious chunk"
        )

        print(
            f"Document: {document_id}"
        )

        print(
            f"Chunk: {chunk_id}"
        )

        print(
            f"Similarity: {max_score:.4f}"
        )


        # ----------------------------------------------------
        # Security LLM
        # ----------------------------------------------------

        classification = classify_text(
            text,
            top_examples
        )


        if (
            classification.decision.value
            == "MALICIOUS"
        ):

            status = "MALICIOUS"

        elif (
            classification.decision.value
            == "SAFE"
        ):

            status = "SAFE"

        else:

            status = "UNCERTAIN"


        result = {
            "chunk_id": chunk_id,
            "document_id": document_id,
            "chunk_hash": chunk_hash,
            "status": status,
            "security_score": max_score,
            "decision": "LLM",
            "category": classification.category,
            "confidence": classification.confidence,
            "reason": classification.reason,
            "matched_examples": top_examples
        }

        self.state[
            chunk_hash
        ] = result

        return result


    # --------------------------------------------------------
    # Scan all chunks
    # --------------------------------------------------------

    def scan_documents(
        self,
        documents: list[Document]
    ):

        if not documents:

            return {
                "safe_documents": [],
                "quarantined_documents": [],
                "results": []
            }


        # ----------------------------------------------------
        # Embed chunks in batches
        # ----------------------------------------------------

        vectors = []

        for start in range(
            0,
            len(documents),
            EMBEDDING_BATCH_SIZE
        ):

            batch = documents[
                start:
                start + EMBEDDING_BATCH_SIZE
            ]

            texts = [
                document.page_content
                for document in batch
            ]

            print(
                f"[Security] Embedding "
                f"{start + len(batch)}/"
                f"{len(documents)} chunks"
            )

            batch_vectors = (
                embeddings.embed_documents(
                    texts
                )
            )

            vectors.extend(
                batch_vectors
            )


        # ----------------------------------------------------
        # Analyze chunks
        # ----------------------------------------------------

        results = []

        document_status = {}

        for index, (
            document,
            vector
        ) in enumerate(
            zip(
                documents,
                vectors
            )
        ):

            result = self.scan_chunk(
                document,
                index,
                vector
            )

            results.append(
                result
            )

            document_id = (
                result["document_id"]
            )

            current_status = (
                document_status.get(
                    document_id,
                    "SAFE"
                )
            )

            if result["status"] in (
                "MALICIOUS",
                "UNCERTAIN"
            ):

                document_status[
                    document_id
                ] = "QUARANTINED"

            elif current_status != "QUARANTINED":

                document_status[
                    document_id
                ] = "SAFE"


        save_state(
            self.state
        )


        # ----------------------------------------------------
        # Separate documents
        # ----------------------------------------------------

        safe_documents = []

        quarantined_documents = set()

        for result in results:

            if result["status"] in (
                "MALICIOUS",
                "UNCERTAIN"
            ):

                quarantined_documents.add(
                    result["document_id"]
                )


        for document in documents:

            document_id = (
                get_document_id(
                    document
                )
            )

            if document_id in (
                quarantined_documents
            ):

                continue

            safe_documents.append(
                document
            )


        return {
            "safe_documents": safe_documents,
            "quarantined_documents": list(
                quarantined_documents
            ),
            "results": results
        }