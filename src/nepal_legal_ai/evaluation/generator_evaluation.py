"""
Component-level evaluation of the GENERATOR, in isolation.

Faithfulness: of the claims in the generated answer, how many are supported
by the context it was given? (Did the generator make things up?)

Answer relevancy: how much of the answer actually addresses the question?

ISOLATION: we feed the generator the GOLDEN context (the known-good chunks),
NOT the retriever's output. So a low score is purely the generator's fault.

    python -m nepal_legal_ai.evaluation.generator_evaluation
"""

from deepeval import evaluate
from deepeval.evaluate import AsyncConfig, ErrorConfig
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
from deepeval.models import OllamaModel
from deepeval.test_case import LLMTestCase

from nepal_legal_ai.evaluation.retriever_evaluation import load_goldens, summarize_by_metric
from nepal_legal_ai.generation.generator import Generator
from nepal_legal_ai.ingestion.vector_store import get_collection

GOLDEN_PATH = "data/golden/generator_golden.json"
GENERATOR_MODEL_NAME = "qwen2.5:7b"
# judge is a different model family than the generator, so it is not grading its own answers
JUDGE_MODEL_NAME = "llama3.1:8b"
THRESHOLD = 0.7


def get_metadata(chunk_ids):
    """Look up page and Article of each golden chunk, so the generator can cite them."""
    collection = get_collection("indexes/chroma", "nepal_law")
    # chroma does not accept duplicate ids, and some questions share the same chunk
    data = collection.get(ids=list(set(chunk_ids)), include=["metadatas"])
    return dict(zip(data["ids"], data["metadatas"]))


def run(limit=None):
    # 1. LOAD the generator golden set (query + ideal_context)
    goldens = load_goldens(GOLDEN_PATH)[:limit]
    metadata = get_metadata([chunk_id for g in goldens for chunk_id in g["source_chunk_ids"]])
    generator = Generator(model=GENERATOR_MODEL_NAME)

    # 2. RUN THE GENERATOR on the GOLDEN context (isolation), build one test case each
    test_cases = []
    for g in goldens:
        context = g["ideal_context"]
        # our generator needs chunks with text + page + article
        chunks = [
            {
                "text": text,
                "page": metadata[chunk_id]["page"],
                "article": metadata[chunk_id].get("article", ""),
            }
            for text, chunk_id in zip(context, g["source_chunk_ids"])
        ]
        # judge only the answer body, the fixed disclaimer is not part of the answer
        answer = generator.generate(g["query"], chunks, add_disclaimer=False)

        test_cases.append(
            LLMTestCase(
                input=g["query"],
                actual_output=answer,  # the generated answer we're judging
                retrieval_context=context,  # faithfulness checks the answer against THIS
            )
        )

    # 3. THE METRICS --- faithfulness (made things up?) and answer relevancy (on topic?)
    judge = OllamaModel(model=JUDGE_MODEL_NAME, temperature=0)
    metrics = [
        FaithfulnessMetric(threshold=THRESHOLD, model=judge, include_reason=True),
        AnswerRelevancyMetric(threshold=THRESHOLD, model=judge, include_reason=True),
    ]

    # 4. EVALUATE --- one case at a time, parallel calls make the local Ollama model time out
    result = evaluate(
        test_cases=test_cases,
        metrics=metrics,
        async_config=AsyncConfig(run_async=False),
        # if one case times out, skip it instead of crashing the whole run
        error_config=ErrorConfig(ignore_errors=True),
        hyperparameters={
            "generator_model": GENERATOR_MODEL_NAME,
            "context": "golden context (isolation)",
            "disclaimer": "added in code, not judged",
            "citations": "Article number from chunk metadata",
            "judge_model": JUDGE_MODEL_NAME,
            "golden_set": GOLDEN_PATH,
        },
    )
    return summarize_by_metric(result)


if __name__ == "__main__":
    summary = run()
    print("\n===== Generator evaluation =====")
    for name, score in summary.items():
        print(f"{name}: {score:.3f}")
