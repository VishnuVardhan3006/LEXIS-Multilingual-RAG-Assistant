import pandas as pd

from src.rag_pipeline import RAGPipeline

print("Loading RAG Pipeline...")

rag = RAGPipeline()

pdf_path = "srmist-scholarship-categories.pdf"

rag.process_document(pdf_path)

df = pd.read_csv("data/evaluation/multilingual_eval.csv")

total_queries = len(df)

successful_responses = 0

for _, row in df.iterrows():

    question = row["question"]

    expected_language = row["language"]

    print("\n----------------------------------")
    print("Question:", question)

    result = rag.ask(question)

    answer = result["answer"]

    print("Answer:", answer[:200])

    detected_language = rag.llm.detect_language(question)

    if detected_language.lower() == expected_language.lower():

        successful_responses += 1

success_rate = successful_responses / total_queries

print("\n==================================")
print("Multilingual Evaluation Results")
print("==================================")

print(f"Language Detection Accuracy: {success_rate:.4f}")
