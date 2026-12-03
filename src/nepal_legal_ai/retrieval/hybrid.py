import re
import sys

from rank_bm25 import BM25Okapi

from nepal_legal_ai.retrieval.retriever import Retriever, in_part


def tokenize(text):
    # lowercase words only, e.g. "Article 64:" -> ["article", "64"]
    return re.findall(r"\w+", text.lower())


class HybridRetriever:
    """Keyword search (BM25) + semantic search (dense), merged with Reciprocal Rank Fusion (RRF)."""

    def __init__(self, candidates=20, rrf_k=60):
        self.dense = Retriever()
        self.candidates = candidates
        self.rrf_k = rrf_k

        # build the BM25 index from every chunk stored in Chroma
        data = self.dense.collection.get(include=["documents", "metadatas"])
        self.chunks = [
            {
                "id": chunk_id,
                "text": text,
                "source": metadata["source"],
                "page": metadata["page"],
                "article": metadata.get("article", ""),
                "part": metadata.get("part", ""),
                "schedule": metadata.get("schedule", ""),
            }
            for chunk_id, text, metadata in zip(data["ids"], data["documents"], data["metadatas"])
        ]
        self.bm25 = BM25Okapi([tokenize(chunk["text"]) for chunk in self.chunks])

    def bm25_search(self, query, top_k, part=None):
        scores = self.bm25.get_scores(tokenize(query))
        best = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        if part:
            best = [i for i in best if in_part(self.chunks[i], part)]
        return [dict(self.chunks[i]) for i in best[:top_k]]

    def retrieve(self, query, top_k=5, part=None):
        # part=3 searches only inside Part 3
        dense_results = self.dense.retrieve(query, top_k=self.candidates, part=part)
        bm25_results = self.bm25_search(query, self.candidates, part=part)

        # RRF: a chunk gets 1 / (k + rank) from each list, chunks found by both lists score higher
        rrf_scores = {}
        chunk_by_id = {}
        for results in (dense_results, bm25_results):
            for rank, chunk in enumerate(results, start=1):
                rrf_scores[chunk["id"]] = rrf_scores.get(chunk["id"], 0) + 1 / (self.rrf_k + rank)
                chunk_by_id[chunk["id"]] = chunk

        best_ids = sorted(rrf_scores, key=rrf_scores.get, reverse=True)[:top_k]
        results = []
        for chunk_id in best_ids:
            chunk = chunk_by_id[chunk_id]
            chunk["rrf_score"] = round(rrf_scores[chunk_id], 4)
            results.append(chunk)
        return results


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "What are the fundamental rights of citizens?"
    retriever = HybridRetriever()
    for chunk in retriever.retrieve(question):
        print(f"\n[rrf {chunk['rrf_score']}] page {chunk['page']} ({chunk['id']})")
        print(chunk["text"][:300])
