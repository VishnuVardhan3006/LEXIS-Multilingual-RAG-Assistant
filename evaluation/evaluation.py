import pandas as pd
import numpy as np


class Evaluator:

    def __init__(self, rag_pipeline):

        self.rag = rag_pipeline

    # -------------------------
    # Hit Rate
    # -------------------------

    def hit_rate_at_k(self, retrieved_chunks, relevant_topics):

        for chunk in retrieved_chunks:

            for topic in relevant_topics:

                if topic.lower() in chunk.lower():

                    return 1

        return 0

    # -------------------------
    # Precision@K
    # -------------------------

    def precision_at_k(self, retrieved_chunks, relevant_topics):

        relevant_found = 0

        for chunk in retrieved_chunks:

            for topic in relevant_topics:

                if topic.lower() in chunk.lower():

                    relevant_found += 1
                    break

        return relevant_found / len(retrieved_chunks)

    # -------------------------
    # Recall@K
    # -------------------------

    def recall_at_k(self, retrieved_chunks, relevant_topics):

        relevant_found = 0

        for topic in relevant_topics:

            for chunk in retrieved_chunks:

                if topic.lower() in chunk.lower():

                    relevant_found += 1
                    break

        return relevant_found / len(relevant_topics)

    # -------------------------
    # F1@K
    # -------------------------

    def f1_at_k(self, precision, recall):

        if precision + recall == 0:

            return 0

        return (2 * precision * recall) / (precision + recall)

    # -------------------------
    # Reciprocal Rank
    # -------------------------

    def reciprocal_rank(self, retrieved_chunks, relevant_topics):

        for rank, chunk in enumerate(retrieved_chunks, start=1):

            for topic in relevant_topics:

                if topic.lower() in chunk.lower():

                    return 1 / rank

        return 0

    # -------------------------
    # MAP@K
    # -------------------------

    def average_precision(self, retrieved_chunks, relevant_topics):

        ap_sum = 0
        relevant_count = 0

        for rank, chunk in enumerate(retrieved_chunks, start=1):

            for topic in relevant_topics:

                if topic.lower() in chunk.lower():

                    relevant_count += 1

                    ap_sum += relevant_count / rank

                    break

        if relevant_count == 0:

            return 0

        return ap_sum / len(relevant_topics)

    # -------------------------
    # Main Evaluation
    # -------------------------

    def evaluate(self, csv_path):

        df = pd.read_csv(csv_path)

        hit_scores = []
        precision_scores = []
        recall_scores = []
        f1_scores = []
        mrr_scores = []
        map_scores = []

        for _, row in df.iterrows():

            question = row["question"]

            relevant_topics = [
                topic.strip() for topic in row["relevant_topics"].split("|")
            ]

            retrieved_chunks = self.rag.retriever.retrieve(question, top_k=3)

            hit = self.hit_rate_at_k(retrieved_chunks, relevant_topics)

            precision = self.precision_at_k(retrieved_chunks, relevant_topics)

            recall = self.recall_at_k(retrieved_chunks, relevant_topics)

            f1 = self.f1_at_k(precision, recall)

            rr = self.reciprocal_rank(retrieved_chunks, relevant_topics)

            ap = self.average_precision(retrieved_chunks, relevant_topics)

            hit_scores.append(hit)
            precision_scores.append(precision)
            recall_scores.append(recall)
            f1_scores.append(f1)
            mrr_scores.append(rr)
            map_scores.append(ap)

        results = {
            "HitRate@3": np.mean(hit_scores),
            "Precision@3": np.mean(precision_scores),
            "Recall@3": np.mean(recall_scores),
            "F1@3": np.mean(f1_scores),
            "MRR": np.mean(mrr_scores),
            "MAP@3": np.mean(map_scores),
        }

        return results
