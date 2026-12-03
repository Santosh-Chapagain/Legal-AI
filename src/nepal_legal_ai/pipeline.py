"""
Full RAG pipeline: question -> retriever -> generator -> answer with sources.

    python -m nepal_legal_ai.pipeline "Does the Constitution of Nepal permit the death penalty?"
"""

import sys

from nepal_legal_ai.generation.generator import Generator, source_info
from nepal_legal_ai.retrieval.hybrid import HybridRetriever
from nepal_legal_ai.retrieval.reranker import RerankingRetriever


class RAGPipeline:
    """Takes a question, returns the answer and the sources used to write it."""

    def __init__(self, top_k=5):
        # best retriever so far (EXP-004): hybrid BM25 + dense with RRF, then bge reranker
        self.retriever = RerankingRetriever(base_retriever=HybridRetriever())
        # best generator setup so far (EXP-G2)
        self.generator = Generator()
        self.top_k = top_k

    def ask(self, question):
        # 1. retrieve the relevant chunks
        chunks = self.retriever.retrieve(question, top_k=self.top_k)
        # 2. generate the answer from those chunks
        answer = self.generator.generate(question, chunks)
        return {"question": question, "answer": answer, "sources": chunks}


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "Does the Constitution of Nepal permit the death penalty?"
    result = RAGPipeline().ask(question)

    print(result["answer"])
    print("\nSources:")
    for i, chunk in enumerate(result["sources"], start=1):
        print(f"  [Source {i}] {source_info(chunk)} ({chunk['id']})")
