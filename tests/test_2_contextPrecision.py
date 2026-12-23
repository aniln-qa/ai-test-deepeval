import asyncio
import sys

from deepeval import evaluate
from deepeval.test_case import LLMTestCase, SingleTurnParams
from deepeval.metrics import ContextualPrecisionMetric
from deepeval.models import OllamaModel

ollama_model = OllamaModel(
    model="qwen2.5:7b",
    base_url="http://localhost:11434",
)

contextualprecision_metric = ContextualPrecisionMetric(
    model=ollama_model,
)



test_case = LLMTestCase(
input="who is the president of the united states?",
# Replace this with the actual output from your LLM application
actual_output="Joe Biden",
expected_output="Joe Biden",
retrieval_context=["Joe Biden","Donald Trump","Barack Obama"])

contextualprecision_metric.measure(test_case)
print(f"Contextual Precision score: {contextualprecision_metric.score}")
evaluate([test_case], [contextualprecision_metric])