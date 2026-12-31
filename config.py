import os
from dotenv import load_dotenv

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
INDEX_NAME = os.getenv("PINECONE_INDEX")

# "claude-..." uses ANTHROPIC_API_KEY, "gemini-..." uses GOOGLE_API_KEY.
MODEL = os.getenv("RAG_MODEL", "gemini-3.5-flash-lite")

# Google's current recommended embedding model
EMBEDDING_MODEL = "gemini-embedding-2"

CHUNK_SIZE = 3000
CHUNK_OVERLAP = 800
TOP_K = 20