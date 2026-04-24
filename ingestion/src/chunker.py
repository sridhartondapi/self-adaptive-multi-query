# source/src/chunker.py

import re
from typing import List, Tuple

import fitz  # PyMuPDF
import pytesseract
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Neo4j + AWS Bedrock
from langchain_neo4j import Neo4jVector
from langchain_aws import BedrockEmbeddings
from langchain_community.graphs import Neo4jGraph

from .filters import extract_filter_names
from .config import (
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    ENABLE_SLOKA_SPLIT,
    DEBUG,
    MAX_EMBED_CHARS,
    NEO4J_URI,
    NEO4J_USERNAME,
    NEO4J_PASSWORD,
    AWS_REGION,
    EMBEDDING_MODEL_ID,
    COLLECTION_NAME,
)


def normalize_text(text: str) -> str:
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_into_slokas(text: str) -> List[str]:
    text = normalize_text(text)
    pattern = r"(?m)^\s*(\d+\.?\s+.*?)(?=\s*\d+\.?\s+|\Z)"
    matches = re.findall(pattern, text, re.DOTALL)
    if DEBUG:
        print(f"[DEBUG] Found {len(matches)} slokas")
    return [m.strip() for m in matches if len(m.strip()) > 30] or text.split("\n\n")


def extract_sloka_number(text: str) -> str:
    # Priority 1: Number at the beginning
    m = re.match(r"^\s*(\d+)\.?\s+", text)
    if m:
        return m.group(1)
    
    # Priority 2: Telugu context
    m = re.search(r"\b(\d+)[.)\s]+[వవి]", text)
    if m:
        return m.group(1)
    
    # Priority 3: Any number fallback
    m = re.search(r"\b(\d{1,3})\b", text)
    return m.group(1) if m else "unknown"


def extract_reference_id(text: str) -> str | None:
    m = re.search(r"\b(\d+/\d+)\b", text)
    return m.group(1) if m else None


def ocr_page(page) -> str:
    pix = page.get_pixmap(dpi=300)
    img = pix.pil_image()
    return pytesseract.image_to_string(img, lang="tel")


def split_long_chunks(text: str) -> List[str]:
    """Split chunks that exceed Cohere/Bedrock embedding limit"""
    if len(text) <= MAX_EMBED_CHARS:
        return [text]

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=MAX_EMBED_CHARS,
        chunk_overlap=100,
        separators=["\n\n", "\n", "॥", "।", ". ", " "],
    )
    return splitter.split_text(text)


def build_neo4j_vector_and_graph(
    chunks: List[Document]
) -> Tuple[Neo4jVector, Neo4jGraph]:
    """Build Vector Index + Property Graph in Neo4j"""
    
    embeddings = BedrockEmbeddings(
        model_id=EMBEDDING_MODEL_ID,
        region_name=AWS_REGION,
    )

    # Neo4j Graph connection
    graph = Neo4jGraph(
        url=NEO4J_URI,
        username=NEO4J_USERNAME,
        password=NEO4J_PASSWORD,
        database="neo4j",
    )

    # Create Vector Store + Vector Index using COLLECTION_NAME
    vector_store = Neo4jVector.from_documents(
        documents=chunks,
        embedding=embeddings,
        url=NEO4J_URI,
        username=NEO4J_USERNAME,
        password=NEO4J_PASSWORD,
        index_name=COLLECTION_NAME,           # Using your config variable
        node_label="Sloka",
        text_node_property="text",
        embedding_node_property="embedding",
        create_id_index=True,
    )

    print(f"[NEO4J] ✅ Vector index '{COLLECTION_NAME}' created with {len(chunks)} nodes.")

    # Build rich property graph relationships
    for doc in chunks:
        sloka_num = doc.metadata.get("sloka_number", "unknown")
        ref_id = doc.metadata.get("reference_id")
        source = doc.metadata["source"]
        page = doc.metadata["page"]
        chunk_idx = doc.metadata["chunk_idx"]
        filters = doc.metadata.get("filters", ["telugu", "sahasranamam"])

        node_id = f"{source}_{sloka_num}_{chunk_idx}"

        # Create / Update Sloka node
        graph.query("""
            MERGE (s:Sloka {id: $node_id})
            SET 
                s.text = $text,
                s.sloka_number = $sloka_num,
                s.reference_id = $ref_id,
                s.page = $page,
                s.source = $source,
                s.chunk_idx = $chunk_idx,
                s.filters = $filters,
                s.language = 'telugu',
                s.chunk_type = $chunk_type
        """, {
            "node_id": node_id,
            "text": doc.page_content,
            "sloka_num": sloka_num,
            "ref_id": ref_id,
            "page": page,
            "source": source,
            "chunk_idx": chunk_idx,
            "filters": filters,
            "chunk_type": doc.metadata.get("chunk_type", "sloka")
        })

        # Sequential relationship: NEXT
        if str(sloka_num).isdigit() and int(sloka_num) > 1:
            prev_node_id = f"{source}_{int(sloka_num)-1}_{chunk_idx-1}"
            graph.query("""
                MATCH (s:Sloka {id: $node_id}), (prev:Sloka {id: $prev_id})
                MERGE (prev)-[:NEXT]->(s)
            """, {"node_id": node_id, "prev_id": prev_node_id})

        # Reference relationship
        if ref_id:
            graph.query("""
                MATCH (s:Sloka {id: $node_id})
                MERGE (r:Sloka {reference_id: $ref_id})
                MERGE (s)-[:REFERENCES]->(r)
            """, {"node_id": node_id, "ref_id": ref_id})

    print(f"[NEO4J] ✅ Property graph enriched with relationships for {len(chunks)} slokas.")
    return vector_store, graph


def generate_chunks_for_file(pdf_path: str, rel_path: str) -> Tuple[List[Document], Neo4jVector, Neo4jGraph]:
    """Main ingestion function"""
    pdf = fitz.open(pdf_path)
    chunks: List[Document] = []
    chunk_idx = 0

    for page_num, page in enumerate(pdf, 1):
        text = ocr_page(page)
        if not text.strip():
            if DEBUG:
                print(f"[DEBUG] Empty page {page_num}")
            continue

        if ENABLE_SLOKA_SPLIT:
            splits = split_into_slokas(text)
            chunk_type = "sloka"
        else:
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=CHUNK_SIZE,
                chunk_overlap=CHUNK_OVERLAP,
                separators=["\n\n", "\n", "॥", "।", ". ", " "],
            )
            splits = splitter.split_text(text)
            chunk_type = "generic"

        for chunk_text in splits:
            chunk_text = chunk_text.strip()
            if len(chunk_text) < 50:
                continue

            sub_chunks = split_long_chunks(chunk_text)

            for sub in sub_chunks:
                filters = extract_filter_names(sub) or ["telugu", "sahasranamam"]

                doc = Document(
                    page_content=sub,
                    metadata={
                        "source": rel_path,
                        "page": page_num,
                        "chunk_idx": chunk_idx,
                        "sloka_number": extract_sloka_number(sub),
                        "reference_id": extract_reference_id(sub),
                        "chunk_type": chunk_type,
                        "language": "telugu",
                        "filters": filters,
                    },
                )
                chunks.append(doc)
                chunk_idx += 1

    if DEBUG:
        print(f"[DEBUG] Total chunks created: {len(chunks)}")

    # Build Neo4j Vector + Graph
    vector_store, graph = build_neo4j_vector_and_graph(chunks)

    return chunks, vector_store, graph