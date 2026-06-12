import faiss
import numpy as np


class VectorStore:

    def __init__(self):

        self.index = None

    def create_index(
        self,
        embeddings
    ):

        dimension = embeddings.shape[1]

        self.index = faiss.IndexFlatL2(
            dimension
        )

        self.index.add(
            np.array(
                embeddings,
                dtype=np.float32
            )
        )

    def search(
        self,
        query_embedding,
        top_k=3
    ):

        distances, indices = self.index.search(
            np.array(
                query_embedding,
                dtype=np.float32
            ),
            top_k
        )

        return distances, indices