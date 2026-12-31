import os

from dotenv import load_dotenv

from config import MODEL

load_dotenv()


# ============================================================
# Pinecone
# ============================================================

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")

SECURITY_INDEX_NAME = os.getenv(
    "SECURITY_INDEX_NAME",
    "rag-security-index"
)

SECURITY_NAMESPACE = os.getenv(
    "SECURITY_NAMESPACE",
    "attack-patterns"
)


# ============================================================
# Embeddings
# ============================================================

SECURITY_EMBEDDING_MODEL = os.getenv(
    "SECURITY_EMBEDDING_MODEL",
    "BAAI/bge-base-en-v1.5"
)

SECURITY_EMBEDDING_DIMENSION = 768


# ============================================================
# Security model
# ============================================================

SECURITY_MODEL = os.getenv(
    "SECURITY_MODEL",
    MODEL
)


# ============================================================
# Detection thresholds
# ============================================================

# Below this score:
# treat the chunk as low-risk and don't call the LLM.
#
# IMPORTANT:
# These are starting values.
# Tune them using your security evaluation dataset.
LOW_RISK_THRESHOLD = float(
    os.getenv(
        "SECURITY_LOW_RISK_THRESHOLD",
        "0.60"
    )
)


# Above this score the chunk is highly suspicious,
# but we STILL send it to the security LLM.
HIGH_RISK_THRESHOLD = float(
    os.getenv(
        "SECURITY_HIGH_RISK_THRESHOLD",
        "0.82"
    )
)


# ============================================================
# Processing
# ============================================================

EMBEDDING_BATCH_SIZE = int(
    os.getenv(
        "SECURITY_EMBEDDING_BATCH_SIZE",
        "64"
    )
)

MAX_SECURITY_LLM_CHARS = int(
    os.getenv(
        "MAX_SECURITY_LLM_CHARS",
        "12000"
    )
)


# ============================================================
# Persistent state
# ============================================================

SECURITY_STATE_FILE = os.getenv(
    "SECURITY_STATE_FILE",
    "data/security_state.json"
)

QUARANTINE_DIR = os.getenv(
    "QUARANTINE_DIR",
    "quarantine"
)