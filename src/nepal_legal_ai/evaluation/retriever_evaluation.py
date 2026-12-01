import json

from deepeval import evaluate
from deepeval.evaluate import AsyncConfig
from deepeval.metrics import ContextualPrecisionMetric, ContextualRecallMetric
from deepeval.models import OllamaModel
from deepeval.test_case import LLMTestCase

from nepal_legal_ai.retrieval.hybrid import HybridRetriever
from nepal_legal_ai.retrieval.reranker import RerankingRetriever

GOLDEN_PATH = "data/golden/retriever_golden.json"
# local judge model running in Ollama (no OpenAI key needed)
JUDGE_MODEL_NAME = "qwen2.5:7b"
THRESHOLD = 0.7
TOP_K = 5


def load_goldens(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def hit_rate_and_mrr(goldens, retrieved_ids):
    """Simple metrics without LLM: was the source chunk retrieved, and at which rank."""
    hits = 0
    reciprocal_rank_sum = 0
    for g, ids in zip(goldens, retrieved_ids):
        if g["source_chunk_id"] in ids:
            hits += 1
            rank = ids.index(g["source_chunk_id"]) + 1
            reciprocal_rank_sum += 1 / rank
    return {
        f"hit_rate@{TOP_K}": hits / len(goldens),
        "mrr": reciprocal_rank_sum / len(goldens),
    }


def summarize_by_metric(result):
    """Average score of each deepeval metric over all test cases."""
    scores = {}
    for test in result.test_results:
        for metric in test.metrics_data:
            if metric.score is not None:
                scores.setdefault(metric.name, []).append(metric.score)
    return {name: sum(values) / len(values) for name, values in scores.items()}


def run(retriever, limit=None):
    # 1. LOAD the golden set
    goldens = load_goldens(GOLDEN_PATH)[:limit]

    # 2. RUN THE RETRIEVER on each question and build one test case per golden
    test_cases = []
    retrieved_ids = []
    for g in goldens:
        retrieved = retriever.retrieve(g["question"], top_k=TOP_K)
        retrieved_ids.append([chunk["id"] for chunk in retrieved])

        test_cases.append(
            LLMTestCase(
                input=g["question"],
                expected_output=g["ideal_answer"],
                retrieval_context=[chunk["text"] for chunk in retrieved],
                actual_output="(generator not evaluated in this run)",
            )
        )

    # 3. THE METRICS --- recall (did we miss?) and precision (ranked well?)
    judge = OllamaModel(model=JUDGE_MODEL_NAME, temperature=0)
    metrics = [
        ContextualRecallMetric(threshold=THRESHOLD, model=judge, include_reason=True),
        ContextualPrecisionMetric(threshold=THRESHOLD, model=judge, include_reason=True),
    ]

    # 4. EVALUATE --- one case at a time, parallel calls make the local Ollama model time out
    result = evaluate(
        test_cases=test_cases,
        metrics=metrics,
        async_config=AsyncConfig(run_async=False),
        hyperparameters={
            "retriever": type(retriever).__name__,
            "embedding_model": "BAAI/bge-m3",
            "vector_db": "chromadb",
            "chunk_size": 1000,
            "chunk_overlap": 150,
            "top_k": TOP_K,
            "judge_model": JUDGE_MODEL_NAME,
            "golden_set": GOLDEN_PATH,
        },
    )

    summary = summarize_by_metric(result)
    summary.update(hit_rate_and_mrr(goldens, retrieved_ids))
    return summary


if __name__ == "__main__":
    # EXP-003: RerankingRetriever() = dense top 20 -> cross-encoder -> top 5
    # EXP-004: hybrid (BM25 + dense, RRF) top 20 -> cross-encoder -> top 5
    summary = run(RerankingRetriever(base_retriever=HybridRetriever()))
    print("\n===== Retriever evaluation =====")
    for name, score in summary.items():
        print(f"{name}: {score:.3f}")
