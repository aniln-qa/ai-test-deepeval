import deepeval.test_case as test_case
from deepeval.metrics import ContextualPrecisionMetric, AnswerRelevancyMetric
from deepeval.models import OllamaModel
from deepeval.dataset import Golden, EvaluationDataset
import deepeval.evaluate
from dotenv import load_dotenv

load_dotenv()
    

model = OllamaModel(
    model="qwen2.5:7b",
    base_url="http://localhost:11434",
)

goldens = [
    Golden(
        input="Name any city in France?",
        expected_output="Any of the cities in France are Paris, Lyon, Marseille, Toulouse, Nice, Nantes, Strasbourg, Montpellier, Bordeaux, Lille.",
        retrieval_context=["Paris", "Lyon", "Marseille", "Toulouse", "Nice", "Nantes", "Strasbourg", "Montpellier", "Bordeaux", "Lille"],
    ),
    Golden(
        input="What is the capital of France?",
        expected_output="Paris",
        retrieval_context=["Paris", "Berlin", "Madrid"],
    ),
]

dataset = EvaluationDataset(goldens=goldens)

for golden in dataset.goldens:
    contextualprecision_metric = ContextualPrecisionMetric(model=model)
    answerrelavancy_metric = AnswerRelevancyMetric(model=model)

    llm_test_case = test_case.LLMTestCase(
        input=golden.input,
        # replace this with the actual output from your LLM application
        actual_output="Paris", 
        expected_output=golden.expected_output,
        retrieval_context=golden.retrieval_context,
    )

    contextualprecision_metric.measure(llm_test_case)
    print(f"Contextual Precision score: {contextualprecision_metric.score}")
    answerrelavancy_metric.measure(llm_test_case)
    print(f"Answer Relevancy score: {answerrelavancy_metric.score}")
    deepeval.evaluate([llm_test_case], [contextualprecision_metric, answerrelavancy_metric])