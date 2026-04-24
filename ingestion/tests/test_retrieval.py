# test_retrieval.py
from ingestion.src.vectorstore import get_vectorstore
from ingestion.src.config import EMBEDDING_MODEL_ID, AWS_PROFILE, AWS_REGION
from langchain_aws import BedrockEmbeddings

import boto3

def get_bedrock_embeddings():
    """Return Bedrock embeddings client."""
    session = boto3.Session(profile_name=AWS_PROFILE)
    bedrock_client = session.client("bedrock-runtime", region_name=AWS_REGION)

    return BedrockEmbeddings(
        model_id=EMBEDDING_MODEL_ID,
        client=bedrock_client
    )

def retrieve_top_chunks(query: str, top_k: int = 10):
    print(f"🔍 Searching for: {query}\n")
    vectorstore = get_vectorstore()
    embeddings = get_bedrock_embeddings()

    # Encode the query
    query_vector = embeddings.embed_query(query)

    # Use Chroma raw collection search
    results = vectorstore._collection.query(
        query_embeddings=[query_vector],
        n_results=top_k,
        include=["documents", "metadatas", "distances"]
    )

    for i, doc in enumerate(results["documents"][0]):
        print(f"\n--- Match {i+1} ---")
        print(doc[:200], "...")  # first 200 chars
        print("Metadata:", results["metadatas"][0][i])
        print("Distance:", results["distances"][0][i])

if __name__ == "__main__":
    question = "Which sloka has భూతభవ్య?"
    retrieve_top_chunks(question, top_k=3)