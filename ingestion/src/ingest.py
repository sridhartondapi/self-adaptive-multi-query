# ingest.py
from pathlib import Path
import sys
import os
sys.path.insert(0, str(Path(__file__).parent.parent))

from .config import DOCUMENT_DIR, CHROMA_PERSIST_DIR
from .chunker import generate_chunks_for_file
from .hash_store import HashStore
from .vectorstore import get_vectorstore, add_documents as add_docs_helper


def run_ingestion():
    """Main ingestion pipeline."""
    pdfs = list(DOCUMENT_DIR.glob("*.pdf"))
    print(f"Found {len(pdfs)} PDFs")
    
    hash_store = HashStore(CHROMA_PERSIST_DIR)
    vectorstore = get_vectorstore()
    
    new_chunks = 0
    for pdf in pdfs:
        if not hash_store.needs_processing(pdf):
            print(f"⏭️  {pdf.name}")
            continue
        
        print(f"🔄 {pdf.name}")
        chunks = generate_chunks_for_file(str(pdf), str(pdf.name))

        BATCH_SIZE = 500
        for i in range(0, len(chunks), BATCH_SIZE):
             batch = chunks[i:i+BATCH_SIZE]
             print(f"   ➡️ Ingesting batch {i//BATCH_SIZE + 1} / {(len(chunks)-1)//BATCH_SIZE + 1} ({len(batch)} chunks)")
             add_docs_helper(vectorstore, batch)
             
        hash_store.mark_processed(pdf)
        new_chunks += len(chunks)
    
    print(f"\n✅ Added {new_chunks} new chunks")
    print(f"📊 Total: {vectorstore.get().get('count', 0)} docs")


if __name__ == "__main__":
    run_ingestion()