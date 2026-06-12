from config import TOP_K


class Retriever:

    def __init__(
        self,
        vector_store,
        embedder,
        chunks
    ):

        self.vector_store = vector_store
        self.embedder = embedder
        self.chunks = chunks

    def retrieve(
        self,
        query,
        top_k=TOP_K
    ):

        query_embedding = (
            self.embedder.create_embeddings(
                [query]
            )
        )

        distances, indices = (
            self.vector_store.search(
                query_embedding,
                top_k
            )
        )

        retrieved_chunks = []

        for idx in indices[0]:

            retrieved_chunks.append(
                self.chunks[idx]
            )

        return retrieved_chunks