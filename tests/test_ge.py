import os
import sys

os.environ.setdefault("DEEPEVAL_PER_ATTEMPT_TIMEOUT_SECONDS_OVERRIDE", "300")
os.environ.setdefault("DEEPEVAL_PER_TASK_TIMEOUT_SECONDS_OVERRIDE", "600")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

from deepeval import evaluate
from deepeval.test_case import LLMTestCase, SingleTurnParams
from deepeval.metrics import GEval
from deepeval.models import OllamaModel

ollama_model = OllamaModel(
    model="qwen2.5:7b",
    base_url="http://localhost:11434",
)

correctness_metric = GEval(
    name="Correctness",
    criteria="Determine if the 'actual output' is correct based on the 'expected output'.",
    evaluation_params=[SingleTurnParams.ACTUAL_OUTPUT, SingleTurnParams.EXPECTED_OUTPUT],
    model=ollama_model,
    async_mode=True,
    threshold=0.5
)

test_case = LLMTestCase(
    input="What is the capital of France?",
    # Replace this with the actual output from your LLM application
    actual_output="France's capital is Paris.",
    expected_output="paris"
)

correctness_metric.measure(test_case)
print(f"Correctness score: {correctness_metric.score}")
# evaluate([test_case], [correctness_metric])