
from __future__ import annotations

from typing import Any

from persian_dataflow.llm.llm_manager import LLMManager
from persian_dataflow.vector_store.vector_retriever import VectorRetriever

from .context_builder import ContextBuilder
from .rag_config import RAGConfig


class RAGEngine:
    """
    Retrieval-Augmented Generation engine.

    Retrieves relevant documents, builds context,
    and generates an answer using an LLMManager.
    """

    def __init__(
        self,
        retriever: VectorRetriever,
        llm_manager: LLMManager,
        config: RAGConfig | None = None,
        context_builder: ContextBuilder | None = None,
    ) -> None:
        if not isinstance(retriever, VectorRetriever):
            raise TypeError(
                "retriever must be a VectorRetriever instance."
            )

        if not isinstance(llm_manager, LLMManager):
            raise TypeError(
                "llm_manager must be an LLMManager instance."
            )

        if config is not None and not isinstance(config, RAGConfig):
            raise TypeError("config must be a RAGConfig instance.")

        if context_builder is not None and not isinstance(
            context_builder, ContextBuilder
        ):
            raise TypeError(
                "context_builder must be a ContextBuilder instance."
            )

        self.retriever = retriever
        self.llm_manager = llm_manager
        self.config = config or RAGConfig()

        self.context_builder = context_builder or ContextBuilder(
            context_separator=self.config.context_separator
        )

    def query(self, question: str) -> dict[str, Any]:
        """
        Retrieve documents and generate an answer.
        """

        if not isinstance(question, str):
            raise TypeError("question must be a string.")

        if not question.strip():
            raise ValueError("question cannot be empty.")

        if self.llm_manager.is_closed:
            raise RuntimeError("LLMManager is closed.")

        retrieved_documents = self.retriever.retrieve(
            query=question.strip(),
            top_k=self.config.top_k,
            min_score=self.config.min_score,
        )

        context = self.context_builder.build(retrieved_documents)

        user_prompt = self.context_builder.build_user_prompt(
            question=question.strip(),
            context=context,
        )

        responses = self.llm_manager.generate(
            user_inputs=[user_prompt],
            system_prompt=self.config.system_prompt,
        )

        if len(responses) != 1:
            raise RuntimeError(
                "LLMManager returned an unexpected response count."
            )

        return {
            "question": question.strip(),
            "answer": responses[0],
            "context": context,
            "sources": retrieved_documents,
            "retrieval_count": len(retrieved_documents),
        }

    def cleanup(self) -> None:
        """
        Release LLM and embedding model resources.

        The RAG engine owns neither dependency, so cleanup is
        intentionally explicit through the owning components.
        """
        pass
