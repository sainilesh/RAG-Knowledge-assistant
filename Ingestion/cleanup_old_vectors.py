from pathlib import Path

from pinecone import Pinecone

from config import (
    PINECONE_API_KEY,
    INDEX_NAME,
)


# ============================================================
# CONFIGURATION
# ============================================================

DOCUMENTS_DIR = Path("data/documents")


# ============================================================
# PINECONE
# ============================================================

pc = Pinecone(
    api_key=PINECONE_API_KEY
)

index = pc.Index(
    INDEX_NAME
)


# ============================================================
# FIND PDFs
# ============================================================

pdf_files = list(
    DOCUMENTS_DIR.glob("*.pdf")
)

print(
    f"\nFound {len(pdf_files)} PDF(s) "
    f"in {DOCUMENTS_DIR}"
)


# ============================================================
# DELETE VECTORS
# ============================================================

for pdf_file in pdf_files:

    source = str(pdf_file)

    print(
        f"\nDeleting vectors for:"
    )

    print(
        f"  {source}"
    )

    index.delete(
        filter={
            "source": {
                "$eq": source
            }
        }
    )

    print(
        "  Deleted."
    )


# ============================================================
# DONE
# ============================================================

print(
    "\n========================================"
)

print(
    "Old vectors for data/documents/ "
    "have been removed."
)

print(
    "You can now run the new ingestion pipeline."
)

print(
    "========================================\n"
)