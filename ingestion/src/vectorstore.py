# vectorstore.py
from typing import List
import boto3
from pathlib import Path

from langchain_chroma import Chroma
from langchain_aws import BedrockEmbeddings
from langchain_core.documents import Document

from .config import (
    COLLECTION_NAME, 
    CHROMA_PERSIST_DIR, 
    S3_PATH,
    EMBEDDING_MODEL_ID,
    AWS_PROFILE, 
    AWS_REGION
)


def get_chroma_client():
    """Get Chroma with Bedrock embeddings."""
    # Explicit boto3 session with profile
    session = boto3.Session(profile_name=AWS_PROFILE)
    bedrock_client = session.client('bedrock-runtime', region_name=AWS_REGION)

    # Bedrock embeddings
    embeddings = BedrockEmbeddings(
        model_id=EMBEDDING_MODEL_ID,
        client=bedrock_client
    )

    # Chroma vectorstore
    chroma = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_PERSIST_DIR)  # Local persist dir
    )
    
    return chroma


def get_vectorstore() -> Chroma:
    """Get or create collection."""
    chroma = get_chroma_client()
    
    try:
        # Test if collection exists
        count = chroma._collection.count()
        print(f"✅ Loaded: {COLLECTION_NAME} ({count} docs)")
    except:
        print(f"🔧 Created: {COLLECTION_NAME}")
    
    return chroma


def add_documents(vectorstore, docs: List[Document]):
    """Add with auto-IDs."""
    vectorstore.add_documents(docs)
    #vectorstore.persist()
    print(f"📝 Added {len(docs)} docs")