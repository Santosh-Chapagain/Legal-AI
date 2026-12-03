"""Add the Article number to chunks already in Chroma, without re-embedding.

    $env:PYTHONPATH="src"; python scripts/add_article_metadata.py
"""

from nepal_legal_ai.ingestion.chunker import add_article_numbers
from nepal_legal_ai.ingestion.vector_store import get_collection

collection = get_collection("indexes/chroma", "nepal_law")
data = collection.get(include=["documents", "metadatas"])

# Articles are found in reading order, so sort chunks by their id number
rows = sorted(
    zip(data["ids"], data["documents"], data["metadatas"]),
    key=lambda row: int(row[0].rsplit("-", 1)[1]),
)
chunks = [{"id": i, "text": text, **metadata} for i, text, metadata in rows]
add_article_numbers(chunks)

collection.update(
    ids=[c["id"] for c in chunks],
    metadatas=[{"source": c["source"], "page": c["page"], "article": c["article"]} for c in chunks],
)
print(f"Added article numbers to {len(chunks)} chunks")
