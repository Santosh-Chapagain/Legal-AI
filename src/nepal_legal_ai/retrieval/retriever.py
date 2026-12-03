import sys

from nepal_legal_ai.ingestion.embedder import load_embedding_model
from nepal_legal_ai.ingestion.vector_store import get_collection


def in_part(chunk, part):
    """True if the chunk belongs to the Part, chunk metadata lists its Parts, e.g. "2, 3"."""
    return str(part) in chunk["part"].split(", ")


class Retriever:
    """Baseline retriever: returns the chunks most similar to the query (cosine similarity)."""

    def __init__(self, chroma_folder="indexes/chroma", collection_name="nepal_law", model_name="BAAI/bge-m3"):
        self.model = load_embedding_model(model_name)
        self.collection = get_collection(chroma_folder, collection_name)

    def retrieve(self, query, top_k=5, part=None):
        query_vector = self.model.encode(query, normalize_embeddings=True)
        # to search inside one Part, rank every chunk and keep only that Part's chunks
        n_results = self.collection.count() if part else top_k
        results = self.collection.query(query_embeddings=[query_vector.tolist()], n_results=n_results)

        chunks = []
        for chunk_id, text, metadata, distance in zip(
            results["ids"][0], results["documents"][0], results["metadatas"][0], results["distances"][0]
        ):
            chunks.append(
                {
                    "id": chunk_id,
                    "text": text,
                    "source": metadata["source"],
                    "page": metadata["page"],
                    "article": metadata.get("article", ""),
                    "part": metadata.get("part", ""),
                    "schedule": metadata.get("schedule", ""),
                    # chroma gives cosine distance, similarity = 1 - distance
                    "score": round(1 - distance, 4),
                }
            )
        if part:
            chunks = [chunk for chunk in chunks if in_part(chunk, part)]
        return chunks[:top_k]


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "What are the fundamental rights of citizens?"
    retriever = Retriever()
    for chunk in retriever.retrieve(question):
        print(f"\n[score {chunk['score']}] page {chunk['page']} ({chunk['id']})")
        print(chunk["text"][:300])
