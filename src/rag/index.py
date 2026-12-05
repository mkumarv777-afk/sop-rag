"""Step 4: embed each chunk and store it in a local chromadb collection."""

from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

MODEL_NAME = "BAAI/bge-small-en-v1.5"
DB_DIR = Path(__file__).resolve().parents[2] / "chroma_db"
COLLECTION = "sop_chunks"


def build_index(chunks: list[dict[str, str]]) -> chromadb.Collection:
    """
    Builds a ChromaDB collection from a list of chunk dictionaries.

    Args:
        chunks (list[dict[str, str]]): List of dictionaries, each with at least a "text" key.
            Example: [{"text": "...", "doc": "...", "section": "..."}, ...]

    Returns:
        chromadb.Collection: The created ChromaDB collection containing the embedded chunks.
    """
    # Step 1: Load the embedding model using SentenceTransformer
    # Input: MODEL_NAME (str), Output: SentenceTransformer instance
    model = SentenceTransformer(MODEL_NAME)

    # Step 2: Encode all chunk "text" values in one call to get embeddings
    # Input: list of str (chunk["text"]), Output: list of vectors
    texts = [chunk["text"] for chunk in chunks]
    embeddings = model.encode(texts, show_progress_bar=True)

    # Step 3: Create a persistent ChromaDB client at DB_DIR
    # Input: DB_DIR (Path), Output: chromadb.PersistentClient instance
    client = chromadb.PersistentClient(str(DB_DIR))

    # Step 4: Delete COLLECTION if it exists to avoid duplicates on reruns
    # Input: COLLECTION (str), Output: None
    if COLLECTION in [c.name for c in client.list_collections()]:
        client.delete_collection(COLLECTION)

    # Step 5: Create COLLECTION and add ids, documents, embeddings, and metadata
    # Input: ids (list[str]), documents (list[str]), embeddings (list), metadata (list[dict])
    collection = client.create_collection(COLLECTION)
    ids = [chunk["id"] for chunk in chunks]
    metadatas = [{"doc": chunk.get("doc", ""), "section": chunk.get("section", "")} for chunk in chunks]
    collection.add(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas
    )

    # Step 6: Return the collection
    return collection


if __name__ == "__main__":
    # Step 7: Build chunks using load_documents and chunk_document from ingest.py
    # Input: None, Output: list of chunk dicts
    from src.rag.ingest import load_documents, chunk_document

       # Example: load_documents returns {filename: text}, chunk_document splits each doc
    docs = load_documents()
    chunks = []
    for name, text in docs.items():
        chunks.extend(chunk_document(name, text))

    # Step 8: Call build_index and print the count (expect 20)
    # Input: chunks (list[dict]), Output: ChromaDB collection, print count
    collection = build_index(chunks)
    print(f"Indexed {collection.count()} chunks (expected 20).")
