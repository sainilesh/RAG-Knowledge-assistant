from sentence_transformers import CrossEncoder
from config import TOP_K


# --------------------------------------------------
# Load reranker once
# --------------------------------------------------

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

reranker = CrossEncoder(
    RERANKER_MODEL
)


# --------------------------------------------------
# Rerank documents
# --------------------------------------------------

def rerank_documents(
    query,
    documents,
    top_k=TOP_K
):
    """
    Rerank retrieved documents using a cross-encoder.

    The cross-encoder receives:
    
        [query, document]

    and produces a relevance score.
    """

    if not documents:
        return []

    pairs = [
        [
            query,
            document.page_content
        ]
        for document in documents
    ]

    scores = reranker.predict(pairs)

    # Attach reranker score
    for document, score in zip(
        documents,
        scores
    ):

        document.metadata[
            "reranker_score"
        ] = float(score)

    # Sort by reranker score
    ranked_documents = sorted(
        documents,
        key=lambda document:
            document.metadata["reranker_score"],
        reverse=True
    )

    return ranked_documents[:top_k]