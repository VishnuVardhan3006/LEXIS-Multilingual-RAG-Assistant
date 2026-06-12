from src.document_loader import DocumentLoader
from src.chunker import TextChunker
from src.embeddings import EmbeddingModel
from src.vector_store import VectorStore
from src.retriever import Retriever
from src.llm_handler import LLMHandler


class RAGPipeline:

    def __init__(self):

        self.loader = DocumentLoader()
        self.chunker = TextChunker()
        self.embedder = EmbeddingModel()
        self.vector_store = VectorStore()
        self.llm = LLMHandler()

        self.chunks = []
        self.retriever = None

        self.chat_history = []

    def process_document(
        self,
        pdf_path
    ):

        text = self.loader.load_pdf(
            pdf_path
        )

        self.chunks = (
            self.chunker.chunk_text(text)
        )

        embeddings = (
            self.embedder.create_embeddings(
                self.chunks
            )
        )

        self.vector_store.create_index(
            embeddings
        )

        self.retriever = Retriever(
            self.vector_store,
            self.embedder,
            self.chunks
        )

    def ask(
        self,
        query
    ):

        retrieved_chunks = (
            self.retriever.retrieve(query)
        )

        context = "\n\n".join(
            chunk[:700]
            for chunk in retrieved_chunks
        )

        answer = (
            self.llm.generate_answer(
                query,
                context
            )
        )

        self.chat_history.append(
            f"User: {query}"
        )

        self.chat_history.append(
            f"Assistant: {answer}"
        )

        self.chat_history = (
            self.chat_history[-4:]
        )

        return {
            "answer": answer,
            "sources": retrieved_chunks
        }