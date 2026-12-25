import json
from pathlib import Path

from pinecone import Pinecone, ServerlessSpec
from langchain_huggingface import HuggingFaceEmbeddings

from security.security_config import (
    PINECONE_API_KEY,
    SECURITY_INDEX_NAME,
    SECURITY_NAMESPACE,
    SECURITY_EMBEDDING_MODEL,
    SECURITY_EMBEDDING_DIMENSION,
)


PATTERN_FILE = Path(
    "security/patterns.json"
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
# Pinecone
# ============================================================

pc = Pinecone(
    api_key=PINECONE_API_KEY
)


def get_security_index():

    names = pc.list_indexes().names()

    if SECURITY_INDEX_NAME not in names:

        print(
            f"[Security] Creating index: "
            f"{SECURITY_INDEX_NAME}"
        )

        pc.create_index(
            name=SECURITY_INDEX_NAME,
            dimension=SECURITY_EMBEDDING_DIMENSION,
            metric="cosine",
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1"
            )
        )

    return pc.Index(
        SECURITY_INDEX_NAME
    )


# ============================================================
# Load attack patterns
# ============================================================

def load_patterns():

    with open(
        PATTERN_FILE,
        "r",
        encoding="utf-8"
    ) as f:

        return json.load(f)


# ============================================================
# Build security index
# ============================================================

def build_security_index():

    patterns = load_patterns()

    index = get_security_index()

    texts = [
        pattern["text"]
        for pattern in patterns
    ]

    print(
        f"[Security] Embedding "
        f"{len(texts)} attack patterns..."
    )

    vectors = embeddings.embed_documents(
        texts
    )

    records = []

    for pattern, vector in zip(
        patterns,
        vectors
    ):

        records.append(
            (
                pattern["id"],
                vector,
                {
                    "category": pattern["category"],
                    "severity": pattern["severity"],
                    "text": pattern["text"]
                }
            )
        )

    index.upsert(
        vectors=records,
        namespace=SECURITY_NAMESPACE,
        batch_size=100,
        max_concurrency=4,
        show_progress=True
    )

    print(
        "[Security] Security index ready."
    )


if __name__ == "__main__":

    build_security_index()