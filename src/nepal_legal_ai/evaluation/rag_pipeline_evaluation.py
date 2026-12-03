"""
End-to-end evaluation of the full RAG pipeline (retriever + generator together).

Unlike the generator eval, the context here is NOT golden: it is whatever the
retriever actually returned, so this measures the real system.

Contextual relevancy: how much of the retrieved context is relevant to the question?
Faithfulness: is every claim in the answer supported by the retrieved context?
Answer relevancy: how much of the answer actually addresses the question?

    python -m nepal_legal_ai.evaluation.rag_pipeline_evaluation
"""

from deepeval import evaluate
from deepeval.evaluate import AsyncConfig, ErrorConfig
from deepeval.metrics import AnswerRelevancyMetric, ContextualRelevancyMetric, FaithfulnessMetric
from deepeval.test_case import LLMTestCase

from nepal_legal_ai.evaluation.retriever_evaluation import load_goldens, summarize_by_metric
from nepal_legal_ai.generation.generator import DISCLAIMER
from nepal_legal_ai.pipeline import RAGPipeline

GOLDEN_PATH = "data/golden/generator_golden.json"  # reuse the queries
# OpenAI judge (reads OPENAI_API_KEY from .env): much faster and more reliable than a local 8B judge
JUDGE_MODEL_NAME = "gpt-4o-mini"
THRESHOLD = 0.7


def run(rag, limit=None):
    # 1. LOAD queries (only the query is used, the context now comes from the pipeline)
    goldens = load_goldens(GOLDEN_PATH)[:limit]

    # 2. RUN THE PIPELINE per query, build a test case from its live output
    test_cases = []
    for g in goldens:
        # retrieve -> rerank -> generate
        result = rag.ask(g["query"])

        test_cases.append(
            LLMTestCase(
                input=g["query"],
                # judge only the answer body, the fixed disclaimer is not part of the answer
                actual_output=result["answer"].replace(DISCLAIMER, "").strip(),
                # what the retriever returned
                retrieval_context=[chunk["text"] for chunk in result["sources"]],
            )
        )

    # 3. THE RAG TRIAD METRICS
    metrics = [
        ContextualRelevancyMetric(threshold=THRESHOLD, model=JUDGE_MODEL_NAME, include_reason=True),
        FaithfulnessMetric(threshold=THRESHOLD, model=JUDGE_MODEL_NAME, include_reason=True),
        AnswerRelevancyMetric(threshold=THRESHOLD, model=JUDGE_MODEL_NAME, include_reason=True),
    ]

    # 4. EVALUATE --- parallel is fine with OpenAI, kept small to stay under new-account rate limits
    result = evaluate(
        test_cases=test_cases,
        metrics=metrics,
        async_config=AsyncConfig(max_concurrent=5),
        # if one case times out, skip it instead of crashing the whole run
        error_config=ErrorConfig(ignore_errors=True),
        hyperparameters={
            "pipeline": "hybrid (BM25 + dense, RRF) + bge-reranker-v2-m3 + qwen2.5:7b",
            "top_k": rag.top_k,
            "judge_model": JUDGE_MODEL_NAME,
            "golden_set": GOLDEN_PATH,
        },
    )
    return summarize_by_metric(result)


if __name__ == "__main__":
    summary = run(RAGPipeline())
    print("\n===== RAG pipeline evaluation =====")
    for name, score in summary.items():
        print(f"{name}: {score:.3f}")
