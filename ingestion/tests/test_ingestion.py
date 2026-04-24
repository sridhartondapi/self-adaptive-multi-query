# test_ingestion.py
from ingestion.src.ingest import run_ingestion
from ingestion.src.vectorstore import get_vectorstore

def test_ingestion_pipeline():
    print("🚀 Running ingestion...")
    run_ingestion()  # run your pipeline

    print("\n🔍 Checking vectorstore...")
    vs = get_vectorstore()

    # Total docs
    total = vs._collection.count()  # use the underlying collection
    print(f"📊 Total chunks in vectorstore: {total}")
    if total == 0:
        print("⚠️ Warning: No documents found in vectorstore. Check collection_name and persist_directory.")
        return

    # Sample docs
    print("\n📄 Sample chunks:")
    sample = vs._collection.get(limit=3, include=["documents", "metadatas"])
    for i, doc in enumerate(sample["documents"]):
        print(f"\n--- Chunk {i+1} ---")
        print(doc[:200], "...")  # first 200 chars
        print("Metadata:", sample["metadatas"][i])

if __name__ == "__main__":
    test_ingestion_pipeline()