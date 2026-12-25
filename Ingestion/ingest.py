from __future__ import annotations

import hashlib
import json
from pathlib import Path

from langchain_core.documents import Document

from Ingestion.document_processor import (
    process_document,
)

from Ingestion.diagram_processor import (
    process_diagrams,
)

from Ingestion.code_processor import (
    discover_code_files,
    file_hash,
    file_id_for,
    process_codebase,
)

from vectorstore import (
    add_documents,
    delete_by_filter,
    delete_by_ids,
)

from bm25 import (
    documents as bm25_documents,
    load_documents,
    save_documents,
    rebuild_index,
)

from security.security_scanner import SecurityScanner


# ============================================================
# Directories
# ============================================================

DOCUMENTS_DIR = Path(
    "data/documents"
)

CODEBASES_DIR = Path(
    "data/codebases"
)

MANIFEST_PATH = Path(
    "data/ingestion_manifest.json"
)

SECURITY_VERSION = "1"


# ============================================================
# Security
# ============================================================

security_scanner = SecurityScanner()


def validate_input_file(path: Path) -> None:
    """Validate an input before it reaches a parser or index."""

    if not path.exists() or not path.is_file():
        raise ValueError(f"Input file does not exist: {path}")

    forbidden_names = {
        ".env",
        ".env.local",
        ".env.production",
        "credentials.json",
        "service-account.json",
    }

    if path.name.lower() in forbidden_names:
        raise ValueError(
            f"Refusing to ingest sensitive configuration file: {path.name}"
        )

    # Prevent a single accidentally huge file from exhausting memory.
    max_size = 250 * 1024 * 1024
    if path.stat().st_size > max_size:
        raise ValueError(
            f"File exceeds the 250 MB ingestion limit: {path}"
        )


def security_scan_documents(documents):
    """Scan chunks before allowing them into Pinecone or BM25."""

    if not documents:
        return {
            "safe_documents": [],
            "quarantined_documents": [],
            "results": [],
        }

    result = security_scanner.scan_documents(documents)

    print(
        f"[Security] Safe chunks: "
        f"{len(result.get('safe_documents', []))}"
    )
    print(
        f"[Security] Quarantined documents: "
        f"{len(result.get('quarantined_documents', []))}"
    )

    return result


# ============================================================
# Manifest
# ============================================================

def load_manifest():

    if not MANIFEST_PATH.exists():

        return {
            "version": 2,
            "documents": {},
            "codebases": {},
        }

    try:

        with open(
            MANIFEST_PATH,
            "r",
            encoding="utf-8",
        ) as f:

            manifest = json.load(f)

        manifest.setdefault(
            "documents",
            {}
        )

        manifest.setdefault(
            "codebases",
            {}
        )

        return manifest

    except Exception:

        print(
            "[Manifest] Invalid manifest. "
            "Starting a new one."
        )

        return {
            "version": 2,
            "documents": {},
            "codebases": {},
        }


def save_manifest(
    manifest,
):

    MANIFEST_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = (
        MANIFEST_PATH.with_suffix(
            ".tmp"
        )
    )

    with open(
        temporary_path,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            manifest,
            f,
            indent=2,
        )

    temporary_path.replace(
        MANIFEST_PATH
    )


# ============================================================
# Hash helpers
# ============================================================

def sha256_file(
    path: Path,
) -> str:

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def pdf_document_id(
    path: Path,
) -> str:

    return (
        "pdf-"
        + sha256_file(path)[:16]
    )


def stable_codebase_id(
    root: Path,
) -> str:

    normalized = str(
        root.resolve()
    ).replace(
        "\\",
        "/",
    ).lower()

    return (
        "code-"
        + hashlib.sha256(
            normalized.encode(
                "utf-8"
            )
        ).hexdigest()[:16]
    )


# ============================================================
# BM25 helpers
# ============================================================

def rebuild_bm25_storage():

    documents = load_documents()

    save_documents(
        documents
    )

    rebuild_index(
        documents
    )

    print(
        f"[BM25] "
        f"{len(documents)} documents indexed"
    )


def remove_bm25_where(
    predicate,
):

    documents = load_documents()

    remaining = []

    removed = 0

    for document in documents:

        if predicate(
            document
        ):
            removed += 1
        else:
            remaining.append(
                document
            )

    if removed:

        print(
            f"[BM25] Removing "
            f"{removed} documents"
        )

    save_documents(
        remaining
    )

    return remaining


def add_to_bm25(
    new_documents,
):

    documents = load_documents()

    existing_ids = {
        (
            doc.metadata.get(
                "chunk_id"
            )
            or doc.metadata.get(
                "image_id"
            )
            or doc.metadata.get(
                "document_id"
            )
            or doc.page_content
        )
        for doc in documents
    }

    added = 0

    for document in new_documents:

        doc_id = (
            document.metadata.get(
                "chunk_id"
            )
            or document.metadata.get(
                "image_id"
            )
            or document.metadata.get(
                "document_id"
            )
            or document.page_content
        )

        if doc_id in existing_ids:

            # Replace the old version.
            documents = [
                existing
                for existing in documents
                if (
                    existing.metadata.get(
                        "chunk_id"
                    )
                    or existing.metadata.get(
                        "image_id"
                    )
                    or existing.metadata.get(
                        "document_id"
                    )
                    or existing.page_content
                ) != doc_id
            ]

        documents.append(
            document
        )

        existing_ids.add(
            doc_id
        )

        added += 1

    print(
        f"[BM25] Added/replaced "
        f"{added} documents"
    )

    save_documents(
        documents
    )


# ============================================================
# PDF processing
# ============================================================

def process_pdf(
    pdf_path: Path,
    manifest,
):

    validate_input_file(pdf_path)

    relative_path = str(
        pdf_path.relative_to(DOCUMENTS_DIR).as_posix()
    )
    content_hash = sha256_file(pdf_path)
    previous = manifest["documents"].get(relative_path)

    # A security version is deliberately part of the manifest.
    # Therefore the first security-enabled ingestion rescans old data.
    if (
        previous
        and previous.get("content_hash") == content_hash
        and previous.get("security_version") == SECURITY_VERSION
        and previous.get("security_status") == "safe"
    ):
        print(f"\n[PDF Unchanged] {relative_path}")
        return False

    document_id = "pdf-" + content_hash[:16]

    print(f"\n[PDF Ingest] {relative_path}")

    # Parse the new version first. The old safe version is kept until
    # the new version has passed the security scan.
    text_documents = process_document(str(pdf_path))

    for index, document in enumerate(text_documents):
        document.metadata.update({
            "document_id": document_id,
            "content_type": "text",
            "source": str(pdf_path),
            "chunk_id": f"{document_id}:text:{index}",
        })

    diagram_documents = process_diagrams(str(pdf_path))

    for index, document in enumerate(diagram_documents):
        document.metadata.update({
            "document_id": document_id,
            "content_type": "diagram",
            "source": str(pdf_path),
        })
        if not document.metadata.get("chunk_id"):
            document.metadata["chunk_id"] = (
                f"{document_id}:diagram:{index}"
            )

    all_documents = text_documents + diagram_documents

    print(
        f"[PDF Chunks] text={len(text_documents)}, "
        f"diagrams={len(diagram_documents)}"
    )

    # --------------------------------------------------------
    # Security gate
    # --------------------------------------------------------
    security_result = security_scan_documents(all_documents)
    quarantined = security_result.get("quarantined_documents", [])

    # Quarantine at document level: if any chunk is malicious or
    # uncertain, NONE of the new version is indexed.
    if quarantined:
        print(f"[SECURITY] QUARANTINED: {relative_path}")
        manifest["documents"][relative_path] = {
            "document_id": previous.get("document_id") if previous else document_id,
            "content_hash": content_hash,
            "security_version": SECURITY_VERSION,
            "security_status": "quarantined",
        }
        # Do not delete/replace the previous safe version.
        return True

    safe_documents = security_result.get("safe_documents", [])

    # --------------------------------------------------------
    # New version is safe. Now replace the old production version.
    # --------------------------------------------------------
    if previous:
        old_document_id = previous.get("document_id")
        if old_document_id and old_document_id != document_id:
            print(f"[PDF Changed] {relative_path}")
            delete_by_filter({
                "document_id": {"$eq": old_document_id}
            })
            remove_bm25_where(
                lambda document: document.metadata.get("document_id") == old_document_id
            )

    for document in safe_documents:
        document.metadata["security_status"] = "safe"
        document.metadata["security_version"] = SECURITY_VERSION

    if safe_documents:
        add_documents(safe_documents)
        add_to_bm25(safe_documents)

    manifest["documents"][relative_path] = {
        "document_id": document_id,
        "content_hash": content_hash,
        "security_version": SECURITY_VERSION,
        "security_status": "safe",
    }

    print(f"[Security] Approved {len(safe_documents)} chunks")
    return True


# ============================================================
# Removed PDFs
# ============================================================

def remove_deleted_pdfs(
    manifest,
):

    if not DOCUMENTS_DIR.exists():
        return False

    current_paths = {
        str(
            path.relative_to(
                DOCUMENTS_DIR
            ).as_posix()
        )
        for path in DOCUMENTS_DIR.rglob(
            "*.pdf"
        )
        if path.is_file()
    }

    changed = False

    for relative_path in list(
        manifest["documents"].keys()
    ):

        if relative_path in current_paths:
            continue

        previous = manifest[
            "documents"
        ][relative_path]

        document_id = previous.get(
            "document_id"
        )

        print(
            f"\n[PDF Removed] "
            f"{relative_path}"
        )

        if document_id:

            delete_by_filter(
                {
                    "document_id": {
                        "$eq":
                            document_id
                    }
                }
            )

            remove_bm25_where(
                lambda document:
                    document.metadata.get(
                        "document_id"
                    ) == document_id
            )

        del manifest[
            "documents"
        ][relative_path]

        changed = True

    return changed


# ============================================================
# Codebase processing
# ============================================================

def process_codebase_incrementally(
    root: Path,
    manifest,
):

    root = root.resolve()
    codebase_key = str(root)
    codebase_id = stable_codebase_id(root)

    all_files = discover_code_files(root)
    current_files = {
        path.relative_to(root).as_posix(): path
        for path in all_files
    }

    codebase_manifest = manifest["codebases"].get(codebase_key)

    if codebase_manifest is None:
        codebase_manifest = {
            "codebase_id": codebase_id,
            "files": {},
        }
    else:
        codebase_id = codebase_manifest.get("codebase_id") or codebase_id

    old_files = codebase_manifest["files"]
    changed_files = []
    deleted_files = []

    # --------------------------------------------------------
    # Discover new/changed files. Do not delete old vectors yet.
    # --------------------------------------------------------
    for relative_path, path in current_files.items():
        validate_input_file(path)
        current_hash = file_hash(path)
        previous = old_files.get(relative_path)

        if (
            previous
            and previous.get("content_hash") == current_hash
            and previous.get("security_version") == SECURITY_VERSION
            and previous.get("security_status") == "safe"
        ):
            continue

        changed_files.append(path)
        print(
            f"\n[Code {'Changed' if previous else 'New'}] {relative_path}"
        )

    for relative_path in list(old_files.keys()):
        if relative_path not in current_files:
            deleted_files.append(relative_path)

    if not changed_files and not deleted_files:
        print(f"\n[Codebase Unchanged] {root}")
        return False

    # --------------------------------------------------------
    # Process and security-scan changed files.
    # --------------------------------------------------------
    new_documents = []
    if changed_files:
        new_documents = process_codebase(
            root,
            codebase_id=codebase_id,
            files=changed_files,
            include_overview=True,
        )

    security_result = security_scan_documents(new_documents)

    if security_result.get("quarantined_documents"):
        # Fail closed for this update. None of the new codebase version
        # is promoted, and all previous safe vectors remain available.
        print(f"[SECURITY] Codebase update quarantined: {root}")
        return True

    safe_documents = security_result.get("safe_documents", [])

    # --------------------------------------------------------
    # Promote the safe update.
    # --------------------------------------------------------
    # Remove the old codebase overview before inserting the new safe
    # overview. This prevents the newly inserted overview from being
    # deleted immediately afterward.
    overview_id = f"{codebase_id}:overview"
    delete_by_ids([overview_id])
    remove_bm25_where(
        lambda document: document.metadata.get("chunk_id") == overview_id
    )

    for path in changed_files:
        relative_path = path.relative_to(root).as_posix()
        previous = old_files.get(relative_path)
        file_id = file_id_for(relative_path)

        if previous:
            delete_by_filter({
                "$and": [
                    {"codebase_id": {"$eq": codebase_id}},
                    {"file_id": {"$eq": file_id}},
                ]
            })
            remove_bm25_where(
                lambda document: (
                    document.metadata.get("codebase_id") == codebase_id
                    and document.metadata.get("file_id") == file_id
                )
            )

        old_files[relative_path] = {
            "file_id": file_id,
            "content_hash": file_hash(path),
            "security_version": SECURITY_VERSION,
            "security_status": "safe",
        }

    for document in safe_documents:
        document.metadata["security_status"] = "safe"
        document.metadata["security_version"] = SECURITY_VERSION

    if safe_documents:
        add_documents(safe_documents)
        add_to_bm25(safe_documents)

    # --------------------------------------------------------
    # Remove deleted files only after the new update passed.
    # --------------------------------------------------------
    for relative_path in deleted_files:
        previous = old_files.get(relative_path)
        if not previous:
            continue

        file_id = previous.get("file_id") or file_id_for(relative_path)
        print(f"\n[Code Removed] {relative_path}")

        delete_by_filter({
            "$and": [
                {"codebase_id": {"$eq": codebase_id}},
                {"file_id": {"$eq": file_id}},
            ]
        })
        remove_bm25_where(
            lambda document: (
                document.metadata.get("codebase_id") == codebase_id
                and document.metadata.get("file_id") == file_id
            )
        )
        del old_files[relative_path]

    manifest["codebases"][codebase_key] = {
        "codebase_id": codebase_id,
        "files": old_files,
    }

    return True


# ============================================================
# Removed codebases
# ============================================================

def remove_deleted_codebases(
    manifest,
):

    if not CODEBASES_DIR.exists():
        return False

    current_codebases = {
        str(
            path.resolve()
        )
        for path in CODEBASES_DIR.iterdir()
        if path.is_dir()
    }

    changed = False

    for key in list(
        manifest["codebases"].keys()
    ):

        if key in current_codebases:
            continue

        previous = (
            manifest["codebases"][
                key
            ]
        )

        codebase_id = previous.get(
            "codebase_id"
        )

        print(
            f"\n[Codebase Removed] "
            f"{key}"
        )

        if codebase_id:

            delete_by_filter(
                {
                    "codebase_id": {
                        "$eq":
                            codebase_id
                    }
                }
            )

            remove_bm25_where(
                lambda document:
                    document.metadata.get(
                        "codebase_id"
                    ) == codebase_id
            )

        del manifest[
            "codebases"
        ][key]

        changed = True

    return changed


# ============================================================
# Main
# ============================================================

def main():

    print(
        "\n"
        "============================================\n"
        "       INCREMENTAL RAG INGESTION\n"
        "============================================"
    )

    DOCUMENTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    CODEBASES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest = load_manifest()

    anything_changed = False

    # ========================================================
    # PDFs
    # ========================================================

    pdf_files = sorted(
        DOCUMENTS_DIR.rglob(
            "*.pdf"
        )
    )

    print(
        f"\nFound "
        f"{len(pdf_files)} PDF files"
    )

    for pdf_path in pdf_files:

        try:

            changed = process_pdf(
                pdf_path,
                manifest,
            )

            anything_changed |= (
                changed
            )

        except Exception as e:

            print(
                f"[PDF Error] "
                f"{pdf_path}: {e}"
            )

    # Remove PDFs that no longer exist.
    anything_changed |= (
        remove_deleted_pdfs(
            manifest
        )
    )

    # ========================================================
    # Codebases
    # ========================================================

    codebase_dirs = sorted(
        path
        for path in CODEBASES_DIR.iterdir()
        if path.is_dir()
    )

    print(
        f"\nFound "
        f"{len(codebase_dirs)} codebases"
    )

    for codebase_dir in (
        codebase_dirs
    ):

        try:

            changed = (
                process_codebase_incrementally(
                    codebase_dir,
                    manifest,
                )
            )

            anything_changed |= (
                changed
            )

        except Exception as e:

            print(
                f"[Codebase Error] "
                f"{codebase_dir}: {e}"
            )

    # Remove deleted codebases.
    anything_changed |= (
        remove_deleted_codebases(
            manifest
        )
    )

    # ========================================================
    # Persist manifest
    # ========================================================

    save_manifest(
        manifest
    )

    # ========================================================
    # Rebuild BM25 once
    # ========================================================

    if anything_changed:

        rebuild_bm25_storage()

    print(
        "\n"
        "============================================\n"
        "           INGESTION COMPLETE\n"
        "============================================"
    )


if __name__ == "__main__":
    main()