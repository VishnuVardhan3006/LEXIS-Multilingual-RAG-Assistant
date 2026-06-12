from src.rag_pipeline import RAGPipeline
from evaluation.evaluation import Evaluator

rag = RAGPipeline()

rag.process_document("srmist-scholarship-categories.pdf")

evaluator = Evaluator(rag)

results = evaluator.evaluate("data/evaluation/retrieval_benchmark.csv")

print("\nEvaluation Results\n")

for metric, value in results.items():

    print(f"{metric}: {value:.4f}")
