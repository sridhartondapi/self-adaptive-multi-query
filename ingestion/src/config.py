from dotenv import load_dotenv
import os
from pathlib import Path

load_dotenv()

# ======================
# Project Paths
# ======================
DOCUMENT_DIR = Path(os.getenv("DOCUMENT_DIR", "./ingestion/source/reports"))

# ======================
# Neo4j Configuration (New - Main Database)
# ======================
NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")

# Optional: Add validation
if not all([NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD]):
    raise ValueError("❌ Missing Neo4j credentials in .env file! Check NEO4J_URI, NEO4J_USERNAME, and NEO4J_PASSWORD.")

# ======================
# AWS Bedrock + Embeddings
# ======================
AWS_PROFILE = os.getenv("AWS_PROFILE", "default")
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
EMBEDDING_MODEL_ID = os.getenv("EMBEDDING_MODEL_ID", "cohere.embed-multilingual-v3")

# ======================
# Chunking Settings
# ======================
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))
MAX_EMBED_CHARS = 2000

DOCUMENT_LANGUAGE = "telugu"
DEBUG = True
ENABLE_SLOKA_SPLIT = True

# ======================
# Metadata & Collection
# ======================
METADATA_FIELDS = ["sloka_number", "source", "reference_id", "chunk_type", "filters"]
COLLECTION_NAME = "vishnu_sahasranamam_telugu"   # Used as Neo4j index name

# ======================
# S3 (keeping for future / backup if needed)
# ======================
S3_BUCKET = "hybrid-rag-linear-flow"
S3_PREFIX = "chroma_db/"          # You can repurpose or ignore later

print(f"🚀 Config loaded successfully (Neo4j mode):")
print(f"   DOCUMENT_DIR     : {DOCUMENT_DIR}")
print(f"   NEO4J_URI        : {NEO4J_URI}")
print(f"   Embedding Model  : {EMBEDDING_MODEL_ID}")
print(f"   Region           : {AWS_REGION}")
print(f"   Chunk Size       : {CHUNK_SIZE}")