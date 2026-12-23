from pathlib import Path

import deepeval.test_case as test_case
from deepeval.metrics import ContextualPrecisionMetric, AnswerRelevancyMetric
from deepeval.models import OllamaModel
from deepeval.dataset import EvaluationDataset
from dotenv import load_dotenv

load_dotenv()
    

model = OllamaModel(
    model="qwen2.5:7b",
    base_url="http://localhost:11434",
)

dataset = EvaluationDataset()
goldens_file = Path(__file__).with_name("goldens.json")
dataset.add_goldens_from_json_file(str(goldens_file))

for golden in dataset.goldens:
    contextualprecision_metric = ContextualPrecisionMetric(model=model)
    answerrelavancy_metric = AnswerRelevancyMetric(model=model)

    llm_test_case = test_case.LLMTestCase(
        input=golden.input,
        actual_output=golden.actual_output,
        expected_output=golden.expected_output,
        retrieval_context=golden.retrieval_context,
    )

    contextualprecision_metric.measure(llm_test_case)
    print(f"Contextual Precision score: {contextualprecision_metric.score}")
    answerrelavancy_metric.measure(llm_test_case)
    print(f"Answer Relevancy score: {answerrelavancy_metric.score}")