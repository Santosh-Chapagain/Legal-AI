import sys

from nepal_legal_ai.ingestion.embedder import load_embedding_model
from nepal_legal_ai.ingestion.vector_store import get_collection


class Retriever:
    """Baseline retriever: returns the chunks most similar to the query (cosine similarity)."""

    def __init__(self, chroma_folder="indexes/chroma", collection_name="nepal_law", model_name="BAAI/bge-m3"):
        self.model = load_embedding_model(model_name)
        self.collection = get_collection(chroma_folder, collection_name)

    def retrieve(self, query, top_k=5):
        query_vector = self.model.encode(query, normalize_embeddings=True)
        results = self.collection.query(query_embeddings=[query_vector.tolist()], n_results=top_k)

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
                    # chroma gives cosine distance, similarity = 1 - distance
                    "score": round(1 - distance, 4),
                }
            )
        return chunks


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "What are the fundamental rights of citizens?"
    retriever = Retriever()
    for chunk in retriever.retrieve(question):
        print(f"\n[score {chunk['score']}] page {chunk['page']} ({chunk['id']})")
        print(chunk["text"][:300])
