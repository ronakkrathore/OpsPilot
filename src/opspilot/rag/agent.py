from opspilot.rag.embeddings import EmbeddingModel
from opspilot.rag.generator import RAGGenerator
from opspilot.rag.retriever import retrieve_reranked_chunks


class RAGAgent:
    """Compose retrieval, reranking, and answer generation."""

    def __init__(self):
        self.embedding_model = EmbeddingModel()
        self.generator = RAGGenerator()

    async def run(self, question: str) -> dict:
        """Answer a question using internal documentation."""

        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question cannot be empty.")

        chunks = retrieve_reranked_chunks(
            question=question,
            embedding_model=self.embedding_model,
            top_k=8,
            candidate_pool_size=30,
        )

        generated = await self.generator.generate(
            question=question,
            chunks=chunks,
        )

        return {
            "question": question,
            "final_answer": generated.answer,
            "sources": generated.sources,
            "error": "",
        }