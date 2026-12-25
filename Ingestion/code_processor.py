from __future__ import annotations

import hashlib
import re
from collections import Counter
from pathlib import Path
from typing import Iterable

from langchain_core.documents import Document
from tree_sitter_language_pack import ProcessConfig, process


# ============================================================
# Configuration
# ============================================================

# Maximum source file size we will send to the parser.
MAX_SOURCE_BYTES = 2 * 1024 * 1024  # 2 MB

# Maximum size of one syntax-aware chunk.
# This is a byte limit, not a token limit.
CODE_CHUNK_SIZE = 1600

# Protect the parser from pathological files.
PARSE_TIMEOUT_MS = 5000


# ============================================================
# Language detection
# ============================================================

LANGUAGE_MAP = {
    # Python
    ".py": "python",
    ".pyw": "python",

    # Java
    ".java": "java",

    # JavaScript / TypeScript
    ".js": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".jsx": "javascript",

    ".ts": "typescript",
    ".mts": "typescript",
    ".cts": "typescript",
    ".tsx": "tsx",

    # C / C++
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".cxx": "cpp",
    ".hpp": "cpp",
    ".hh": "cpp",

    # C#
    ".cs": "csharp",

    # Go
    ".go": "go",

    # Rust
    ".rs": "rust",

    # Kotlin
    ".kt": "kotlin",
    ".kts": "kotlin",

    # PHP
    ".php": "php",

    # Ruby
    ".rb": "ruby",

    # Swift
    ".swift": "swift",

    # Dart
    ".dart": "dart",

    # Scala
    ".scala": "scala",

    # Shell
    ".sh": "bash",
    ".bash": "bash",

    # SQL
    ".sql": "sql",

    # Web
    ".html": "html",
    ".htm": "html",
    ".css": "css",

    # Data/configuration
    ".json": "json",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
    ".xml": "xml",

    # Markdown
    ".md": "markdown",
}


SPECIAL_FILES = {
    "Dockerfile": "dockerfile",
    "Makefile": "make",
    "Jenkinsfile": "groovy",
}


# ============================================================
# Directories we should never index
# ============================================================

IGNORED_DIRECTORIES = {
    ".git",
    ".hg",
    ".svn",

    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",

    "node_modules",

    "venv",
    ".venv",
    "env",
    ".env",

    "target",
    "build",
    "dist",
    "out",

    ".idea",
    ".vscode",

    "coverage",
    ".coverage",

    "vendor",

    # Common generated directories
    ".next",
    ".nuxt",
    ".turbo",
    ".gradle",
}


# ============================================================
# Files that should NEVER be indexed
# ============================================================

IGNORED_FILENAMES = {
    ".env",
    ".env.local",
    ".env.development",
    ".env.production",
    ".env.test",

    "id_rsa",
    "id_dsa",
    "id_ecdsa",
    "id_ed25519",

    "credentials",
    "credentials.json",

    "secrets.json",
    "secrets.yaml",
    "secrets.yml",
}


IGNORED_EXTENSIONS = {
    # Images
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".bmp",
    ".ico",
    ".svg",

    # Audio/video
    ".mp3",
    ".wav",
    ".mp4",
    ".avi",
    ".mov",
    ".mkv",

    # Archives
    ".zip",
    ".rar",
    ".7z",
    ".tar",
    ".gz",

    # Compiled/binary
    ".exe",
    ".dll",
    ".so",
    ".dylib",
    ".class",
    ".pyc",
    ".pyo",

    # Databases
    ".db",
    ".sqlite",
    ".sqlite3",

    # Certificates/keys
    ".pem",
    ".key",
    ".crt",
    ".cer",
    ".p12",
    ".pfx",
    ".jks",

    # Fonts
    ".woff",
    ".woff2",
    ".ttf",
    ".otf",
}


# ============================================================
# Utility functions
# ============================================================

def sha256_text(value: str) -> str:
    return hashlib.sha256(
        value.encode("utf-8")
    ).hexdigest()


def file_hash(path: Path) -> str:
    """
    Hash the complete file contents.
    """
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def file_id_for(relative_path: str) -> str:
    """
    Stable ID based on the file's path.

    Important:
    The ID does NOT change when the file contents change.

    That allows us to delete all old chunks belonging to a
    changed file using:

        codebase_id + file_id
    """

    normalized = relative_path.replace("\\", "/").lower()

    return sha256_text(normalized)[:16]


def chunk_id_for(
    codebase_id: str,
    file_id: str,
    chunk_index: int,
) -> str:

    return (
        f"{codebase_id}:"
        f"file:{file_id}:"
        f"chunk:{chunk_index}"
    )


def language_for_file(path: Path) -> str | None:

    if path.name in SPECIAL_FILES:
        return SPECIAL_FILES[path.name]

    return LANGUAGE_MAP.get(
        path.suffix.lower()
    )


def is_probably_binary(data: bytes) -> bool:

    # NUL bytes are a strong signal that this is binary.
    return b"\x00" in data


# ============================================================
# Repository traversal
# ============================================================

def discover_code_files(
    root: Path,
) -> list[Path]:

    root = root.resolve()

    if not root.exists():
        raise FileNotFoundError(
            f"Codebase folder does not exist: {root}"
        )

    if not root.is_dir():
        raise NotADirectoryError(
            f"Expected a directory: {root}"
        )

    files = []

    for path in root.rglob("*"):

        if not path.is_file():
            continue

        relative_parts = path.relative_to(root).parts

        # Ignore generated/dependency directories.
        if any(
            part in IGNORED_DIRECTORIES
            for part in relative_parts
        ):
            continue

        # Ignore secrets.
        if path.name in IGNORED_FILENAMES:
            continue

        # Ignore binary files.
        if path.suffix.lower() in IGNORED_EXTENSIONS:
            continue

        # Only process known source/config/document files.
        language = language_for_file(path)

        if language is None:
            continue

        try:
            if path.stat().st_size > MAX_SOURCE_BYTES:
                print(
                    f"[Code Skip] Too large: {path}"
                )
                continue
        except OSError:
            continue

        files.append(path)

    return sorted(files)


# ============================================================
# Fallback chunking
# ============================================================

def fallback_line_chunks(
    source: str,
    chunk_size_lines: int = 80,
    overlap_lines: int = 10,
):
    """
    Fallback for files where tree-sitter cannot parse the
    language or the parser fails.

    This is deliberately only a fallback.
    """

    lines = source.splitlines()

    if not lines:
        return []

    chunks = []

    start = 0

    while start < len(lines):

        end = min(
            start + chunk_size_lines,
            len(lines),
        )

        content = "\n".join(
            lines[start:end]
        )

        chunks.append(
            {
                "content": content,
                "start_line": start,
                "end_line": end - 1,
                "node_types": [],
                "context_path": [],
                "symbols_defined": [],
                "has_error_nodes": True,
            }
        )

        if end == len(lines):
            break

        start = max(
            start + 1,
            end - overlap_lines,
        )

    return chunks


# ============================================================
# Process one source file
# ============================================================

def process_code_file(
    file_path: Path,
    codebase_root: Path,
    codebase_id: str,
) -> list[Document]:

    relative_path = file_path.relative_to(
        codebase_root
    ).as_posix()

    language = language_for_file(file_path)

    if language is None:
        return []

    try:
        raw_bytes = file_path.read_bytes()
    except OSError as e:

        print(
            f"[Code Error] "
            f"{relative_path}: {e}"
        )

        return []

    if not raw_bytes:
        return []

    if is_probably_binary(raw_bytes):
        print(
            f"[Code Skip] Binary file: "
            f"{relative_path}"
        )
        return []

    if len(raw_bytes) > MAX_SOURCE_BYTES:
        print(
            f"[Code Skip] File too large: "
            f"{relative_path}"
        )
        return []

    source = raw_bytes.decode(
        "utf-8",
        errors="replace",
    )

    current_file_id = file_id_for(
        relative_path
    )

    try:

        config = ProcessConfig(
            language=language,

            # Structural information
            structure=True,
            imports=True,
            exports=True,

            # Useful for RAG
            comments=True,
            docstrings=True,
            symbols=True,

            # Detect malformed code
            diagnostics=True,

            # Syntax-aware RAG chunks
            chunk_max_size=CODE_CHUNK_SIZE,

            # Safety limits
            max_source_bytes=MAX_SOURCE_BYTES,
            parse_timeout_ms=PARSE_TIMEOUT_MS,
        )

        result = process(
            source,
            config,
        )

        chunks = result.chunks

    except Exception as e:

        print(
            f"[Tree-sitter Error] "
            f"{relative_path}: {e}"
        )

        chunks = None

    # --------------------------------------------------------
    # Fallback
    # --------------------------------------------------------

    if not chunks:

        fallback_chunks = fallback_line_chunks(
            source
        )

        return [
            create_code_document(
                codebase_id=codebase_id,
                codebase_root=codebase_root,
                file_path=file_path,
                file_id=current_file_id,
                language=language,
                chunk_index=index,
                content=chunk["content"],
                start_line=chunk["start_line"],
                end_line=chunk["end_line"],
                node_types=chunk["node_types"],
                context_path=chunk["context_path"],
                symbols_defined=chunk["symbols_defined"],
                has_error_nodes=chunk["has_error_nodes"],
            )
            for index, chunk in enumerate(
                fallback_chunks
            )
        ]

    # --------------------------------------------------------
    # Tree-sitter chunks
    # --------------------------------------------------------

    documents = []

    for index, chunk in enumerate(chunks):

        content = getattr(
            chunk,
            "content",
            "",
        )

        if not content or not content.strip():
            continue

        metadata = getattr(
            chunk,
            "metadata",
            None,
        )

        node_types = list(
            getattr(
                metadata,
                "node_types",
                [],
            ) or []
        )

        context_path = list(
            getattr(
                metadata,
                "context_path",
                [],
            ) or []
        )

        symbols_defined = list(
            getattr(
                metadata,
                "symbols_defined",
                [],
            ) or []
        )

        has_error_nodes = bool(
            getattr(
                metadata,
                "has_error_nodes",
                False,
            )
        )

        start_line = int(
            getattr(
                chunk,
                "start_line",
                0,
            )
        )

        end_line = int(
            getattr(
                chunk,
                "end_line",
                start_line,
            )
        )

        documents.append(
            create_code_document(
                codebase_id=codebase_id,
                codebase_root=codebase_root,
                file_path=file_path,
                file_id=current_file_id,
                language=language,
                chunk_index=index,
                content=content,
                start_line=start_line,
                end_line=end_line,
                node_types=node_types,
                context_path=context_path,
                symbols_defined=symbols_defined,
                has_error_nodes=has_error_nodes,
            )
        )

    return documents


# ============================================================
# Create LangChain Document
# ============================================================

def create_code_document(
    codebase_id: str,
    codebase_root: Path,
    file_path: Path,
    file_id: str,
    language: str,
    chunk_index: int,
    content: str,
    start_line: int,
    end_line: int,
    node_types: Iterable[str],
    context_path: Iterable[str],
    symbols_defined: Iterable[str],
    has_error_nodes: bool,
) -> Document:

    relative_path = file_path.relative_to(
        codebase_root
    ).as_posix()

    node_types = list(node_types)
    context_path = list(context_path)
    symbols_defined = list(symbols_defined)

    # Convert zero-based parser lines to human/editor lines.
    display_start_line = start_line + 1
    display_end_line = end_line + 1

    # --------------------------------------------------------
    # Determine rough symbol type.
    # --------------------------------------------------------

    node_text = " ".join(
        node_types
    ).lower()

    if "method" in node_text:
        symbol_type = "method"

    elif "function" in node_text:
        symbol_type = "function"

    elif any(
        keyword in node_text
        for keyword in [
            "class",
            "interface",
            "struct",
            "trait",
            "enum",
        ]
    ):
        symbol_type = "type"

    elif "import" in node_text:
        symbol_type = "import"

    else:
        symbol_type = "code"

    # --------------------------------------------------------
    # Build searchable text.
    #
    # This is intentionally more than just the source code.
    # It gives BGE/BM25 useful repository context.
    # --------------------------------------------------------

    header = f"""
CODEBASE: {codebase_id}

FILE: {relative_path}

LANGUAGE: {language}

SYMBOL TYPE: {symbol_type}

LINES: {display_start_line}-{display_end_line}

CONTEXT:
{", ".join(context_path) if context_path else "file-level"}

SYMBOLS:
{", ".join(symbols_defined) if symbols_defined else "none"}

AST NODE TYPES:
{", ".join(node_types) if node_types else "none"}

SOURCE CODE:
""".strip()

    page_content = (
        header
        + "\n"
        + content.strip()
    )

    chunk_id = chunk_id_for(
        codebase_id,
        file_id,
        chunk_index,
    )

    return Document(
        page_content=page_content,
        metadata={
            "document_id": codebase_id,
            "codebase_id": codebase_id,

            "file_id": file_id,

            "chunk_id": chunk_id,

            "source": str(
                file_path
            ),

            "relative_path": relative_path,

            "content_type": "code",

            "language": language,

            "symbol_type": symbol_type,

            "symbol_name": (
                symbols_defined[0]
                if symbols_defined
                else ""
            ),

            "parent_symbol": (
                context_path[0]
                if context_path
                else ""
            ),

            "symbols": symbols_defined,

            "context_path": context_path,

            "start_line": display_start_line,
            "end_line": display_end_line,

            "node_types": node_types,

            "has_parse_errors": has_error_nodes,
        },
    )


# ============================================================
# Codebase overview
# ============================================================

def create_codebase_overview(
    root: Path,
    codebase_id: str,
    files: list[Path],
) -> Document:

    language_counts = Counter()

    relative_files = []

    for path in files:

        language = language_for_file(path)

        if language:
            language_counts[
                language
            ] += 1

        relative_files.append(
            path.relative_to(root).as_posix()
        )

    relative_files.sort()

    lines = [
        "CODEBASE OVERVIEW",
        "",
        f"CODEBASE ID: {codebase_id}",
        f"ROOT: {root}",
        "",
        "LANGUAGES:",
    ]

    for language, count in sorted(
        language_counts.items()
    ):
        lines.append(
            f"- {language}: {count} files"
        )

    lines.extend(
        [
            "",
            "FILES:",
        ]
    )

    # Prevent an enormous overview vector.
    MAX_FILES_IN_OVERVIEW = 1000

    for path in relative_files[
        :MAX_FILES_IN_OVERVIEW
    ]:
        lines.append(
            f"- {path}"
        )

    if len(relative_files) > MAX_FILES_IN_OVERVIEW:
        lines.append(
            f"- ... "
            f"{len(relative_files) - MAX_FILES_IN_OVERVIEW} "
            f"more files"
        )

    overview_text = "\n".join(lines)

    return Document(
        page_content=overview_text,
        metadata={
            "document_id": codebase_id,
            "codebase_id": codebase_id,

            "file_id": "overview",

            "chunk_id": (
                f"{codebase_id}:overview"
            ),

            "source": str(root),

            "relative_path": "",

            "content_type": "codebase_overview",

            "language": "repository",
        },
    )


# ============================================================
# Main codebase processor
# ============================================================

def process_codebase(
    codebase_path,
    codebase_id: str | None = None,
    files: list[Path] | None = None,
    include_overview: bool = True,
) -> list[Document]:

    root = Path(
        codebase_path
    ).resolve()

    if not root.exists():
        raise FileNotFoundError(
            f"Codebase not found: {root}"
        )

    if not root.is_dir():
        raise NotADirectoryError(
            f"Expected codebase directory: {root}"
        )

    # Stable ID for this codebase.
    if codebase_id is None:

        normalized_path = str(
            root
        ).replace("\\", "/").lower()

        codebase_id = (
            "code-"
            + sha256_text(
                normalized_path
            )[:16]
        )

    # --------------------------------------------------------
    # All files are needed for the repository overview.
    # --------------------------------------------------------

    all_files = discover_code_files(
        root
    )

    # --------------------------------------------------------
    # If no specific files were provided, process everything.
    # --------------------------------------------------------

    files_to_process = (
        all_files
        if files is None
        else [
            Path(file).resolve()
            for file in files
        ]
    )

    documents = []

    print(
        f"\n[Codebase] {root}"
    )

    print(
        f"[Codebase ID] {codebase_id}"
    )

    print(
        f"[Files discovered] "
        f"{len(all_files)}"
    )

    print(
        f"[Files to process] "
        f"{len(files_to_process)}"
    )

    # --------------------------------------------------------
    # Process source files.
    # --------------------------------------------------------

    for file_path in files_to_process:

        if not file_path.exists():
            continue

        print(
            f"  [Code] "
            f"{file_path.relative_to(root)}"
        )

        try:

            file_documents = process_code_file(
                file_path=file_path,
                codebase_root=root,
                codebase_id=codebase_id,
            )

            documents.extend(
                file_documents
            )

            print(
                f"    -> "
                f"{len(file_documents)} chunks"
            )

        except Exception as e:

            print(
                f"  [Code Error] "
                f"{file_path}: {e}"
            )

    # --------------------------------------------------------
    # Repository-level overview.
    # --------------------------------------------------------

    if include_overview:

        documents.insert(
            0,
            create_codebase_overview(
                root=root,
                codebase_id=codebase_id,
                files=all_files,
            )
        )

    print(
        f"[Codebase Complete] "
        f"{len(documents)} documents"
    )

    return documents