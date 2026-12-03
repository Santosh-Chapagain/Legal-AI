import sys

from sentence_transformers import CrossEncoder

from nepal_legal_ai.retrieval.retriever import Retriever


class RerankingRetriever:
    """Get many candidates from a base retriever, then a cross-encoder picks the best ones."""

    # EXP-002 used "cross-encoder/ms-marco-MiniLM-L6-v2" (MRR dropped), now trying a stronger reranker
    def __init__(self, base_retriever=None, model_name="BAAI/bge-reranker-v2-m3", candidates=20):
        # base retriever gives the candidates: dense Retriever (EXP-003) or HybridRetriever (EXP-004)
        self.retriever = base_retriever or Retriever()
        self.reranker = CrossEncoder(model_name)
        self.candidates = candidates

    def retrieve(self, query, top_k=5, part=None):
        chunks = self.retriever.retrieve(query, top_k=self.candidates, part=part)

        # cross-encoder reads the question and the chunk together and gives a relevance score
        scores = self.reranker.predict([(query, chunk["text"]) for chunk in chunks])
        for chunk, score in zip(chunks, scores):
            chunk["rerank_score"] = round(float(score), 4)

        chunks.sort(key=lambda chunk: chunk["rerank_score"], reverse=True)
        return chunks[:top_k]


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "What are the fundamental rights of citizens?"
    retriever = RerankingRetriever()
    for chunk in retriever.retrieve(question):
        print(f"\n[rerank {chunk['rerank_score']}] page {chunk['page']} ({chunk['id']})")
        print(chunk["text"][:300])
