"""Step 5: embed a question and fetch the closest SOP chunks from chromadb.

Concept: the question must be embedded with the same model used for the chunks,
or the distances compare vectors from two different spaces.
"""
from functools import lru_cache
from pathlib import Path

import chromadb
from chromadb.api import Collection
from sentence_transformers import SentenceTransformer

MODEL_NAME = "BAAI/bge-small-en-v1.5"
DB_DIR = Path(__file__).resolve().parents[2] / "chroma_db"
COLLECTION = "sop_chunks"


@lru_cache(maxsize=1)
def load_model() -> SentenceTransformer:
    """Load the embedding model once and reuse it on every query."""
    return SentenceTransformer(MODEL_NAME)


def load_collection() -> Collection:
    """Open the sop_chunks collection built in Step 4."""
    # TODO 1: create a chromadb.PersistentClient pointing at DB_DIR
    # TODO 2: return the collection named COLLECTION (get_collection, not create_collection)
    client = chromadb.PersistentClient(path=str(DB_DIR))
    return client.get_collection(COLLECTION)


def embed_question(model: SentenceTransformer, question: str) -> list[float]:
    """Return the embedding of one question as a plain list of floats."""
    # TODO 3: encode the question (one string) and convert the result to a list
    # Hint: model.encode returns a numpy array; chromadb wants list-like input
    return model.encode(question).tolist()


def retrieve(question: str, k: int = 5) -> list[dict]:
    """Return the k closest chunks as dicts with id, doc, section, text, distance."""
    vector = embed_question(load_model(), question)
    result = load_collection().query(query_embeddings=[vector], n_results=k)
    hits = []
    for chunk_id, text, meta, dist in zip(
        result["ids"][0],
        result["documents"][0],
        result["metadatas"][0],
        result["distances"][0],
    ):
        hits.append({
            "id": chunk_id,
            "doc": meta["doc"],
            "section": meta["section"],
            "text": text,
            "distance": dist,
        })
    return hits


if __name__ == "__main__":
    # Check: the top hit should be pump_p101_maintenance.md / "2. Bearing lubrication"
    hits = retrieve("How often should the P-101 pump bearings be relubricated?")
    for hit in hits:
        print(hit["distance"], hit["doc"], hit["section"])
