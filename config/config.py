from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DATA_PATH = DATA_DIR / "football_data.json"
VECTORS_PATH = DATA_DIR / "vectors.npy"
METADATA_PATH = DATA_DIR / "metadata.json"
DOCS_DIR = DATA_DIR / "docs"

# chunking params
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
