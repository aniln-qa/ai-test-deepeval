import os
import sys
import asyncio
import deepeval
import deepeval.evaluate as evaluate
import deepeval.test_case as test_case
from deepeval.metrics import ContextualPrecisionMetric, AnswerRelevancyMetric, GEval
from deepeval.models import OllamaModel

ollama_model = OllamaModel(
    model="qwen2.5:7b",
    base_url="http://localhost:11434",
)
testcase1 = test_case.LLMTestCase(
    input="who is the president of the united states?",
    actual_output="Joe Biden",
    expected_output="Joe Biden",    
    retrieval_context=["Joe Biden","Donald Trump","Barack Obama"]
)
testcase2=test_case.LLMTestCase(
    input="What is the capital of France?",
    actual_output="France's capital is Paris.",
    expected_output="paris",
    retrieval_context=["Paris","Berlin","Madrid"]
)
DeepEval_metrics = [
    ContextualPrecisionMetric(
        model=ollama_model,)
]
evaluate([testcase1,testcase2], DeepEval_metrics)