from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_experimental.text_splitter import SemanticChunker

from vectorstore import get_embeddings


def get_document_id(file_path: str) -> str:
    """
    Create a stable document ID from the filename.

    Example:
        data/documents/handbook.pdf
        -> handbook
    """

    return Path(file_path).stem


def process_document(file_path: str):
    """
    Load a PDF and split it into semantic chunks.

    Returns:
        list[Document]
    """

    document_id = get_document_id(file_path)

    print(f"\nLoading document: {file_path}")

    loader = PyPDFLoader(file_path)

    pages = loader.load()

    print(f"Loaded {len(pages)} pages")

    embeddings = get_embeddings()

    splitter = SemanticChunker(
        embeddings,
        breakpoint_threshold_type="percentile",
        breakpoint_threshold_amount=95
    )

    chunks = splitter.split_documents(pages)

    print(f"Created {len(chunks)} text chunks")

    # --------------------------------------------------
    # Add metadata
    # --------------------------------------------------

    for index, chunk in enumerate(chunks):

        page = chunk.metadata.get("page", 0)

        chunk.metadata.update({
            "document_id": document_id,
            "chunk_id": (
                f"{document_id}:"
                f"page_{page}:"
                f"chunk_{index}"
            ),
            "source": str(file_path),
            "content_type": "text"
        })

    return chunks