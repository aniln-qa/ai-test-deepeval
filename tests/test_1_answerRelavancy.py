import asyncio
import sys

from deepeval import evaluate
from deepeval.test_case import LLMTestCase, SingleTurnParams
from deepeval.metrics import AnswerRelevancyMetric
from deepeval.models import OllamaModel

ollama_model = OllamaModel(
    model="qwen2.5:7b",
    base_url="http://localhost:11434",
)

answerrelavancy_metric = AnswerRelevancyMetric(
    model=ollama_model,
)

test_case = LLMTestCase(
input="who is the president of the united states?",
# Replace this with the actual output from your LLM application
actual_output="Donald Trump",
retrieval_context=["Joe Biden","Donald Trump","Barack Obama"])

answerrelavancy_metric.measure(test_case)
print(f"Answer Relevancy score: {answerrelavancy_metric.score}")
evaluate([test_case], [answerrelavancy_metric])