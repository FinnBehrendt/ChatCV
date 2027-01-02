"""
RAG Pipeline Implementation for ChatCV

This module implements a production-ready retrieval-augmented generation pipeline
for interactive resume querying using LangChain, ChromaDB, and various LLM providers.
"""

import threading
from typing import Any, ClassVar
from uuid import uuid4

from dotenv import load_dotenv
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains.history_aware_retriever import create_history_aware_retriever
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import Runnable, RunnableLambda

from app.config import AppConfig, config, render_chat_system_prompt
from app.modules.conversations import Conversation, ConversationReset, Generation
from app.modules.guardrails import QueryRejected, QueryValidator
from app.modules.messages import Question, Turn, public_sources
from app.modules.model_provider import ModelProvider
from app.modules.progress import report
from app.modules.vectorstore_provider import DocumentHandler, VectorStoreManager
from app.utils.logging_config import rag_logger

# Optional LangSmith integration
try:
    import os

    import langsmith

    # Check if LangSmith should be enabled
    langsmith_tracing = os.getenv("LANGSMITH_TRACING", "false").lower() == "true"
    langsmith_api_key = os.getenv("LANGSMITH_API_KEY")

    if config.monitoring_enabled:
        LANGSMITH_AVAILABLE = False
        rag_logger.info("LangSmith tracing disabled by live monitoring")
    elif langsmith_tracing and langsmith_api_key:
        LANGSMITH_AVAILABLE = True
        rag_logger.info("LangSmith tracing enabled")
    else:
        LANGSMITH_AVAILABLE = False
        rag_logger.info(
            "LangSmith tracing disabled - missing API key or disabled in config"
        )

except ImportError:
    LANGSMITH_AVAILABLE = False
    rag_logger.info("LangSmith not available - continuing without tracing")

# Create a dummy decorator for when langsmith is not available or disabled
if not LANGSMITH_AVAILABLE:

    def langsmith_traceable(*args, **kwargs):
        def decorator(func):
            return func

        return decorator

    # Create a mock langsmith module
    class MockLangsmith:
        traceable = staticmethod(langsmith_traceable)


load_dotenv()


class ChatRAGPipeline:
    """Main RAG pipeline for ChatCV with thread-safe singleton pattern and modular components."""

    _instance: ClassVar["ChatRAGPipeline | None"] = None
    _lock = threading.Lock()
    _initialized: bool = False

    def __new__(cls, settings: AppConfig | None = None):
        """Share the default pipeline and allow independently configured runs."""
        if settings is not None:
            return super().__new__(cls)
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self, settings: AppConfig | None = None):
        """Initialize pipeline only once"""
        if self._initialized:
            return

        rag_logger.info("Initializing ChatRAGPipeline instance")
        self.config = settings if settings is not None else config

        # Initialize modular components
        self.model_provider = ModelProvider(self.config, rag_logger)
        self.vectorstore_manager = VectorStoreManager(self.config, None, rag_logger)
        self.document_manager = DocumentHandler(self.config, rag_logger)
        self.query_validator = QueryValidator(self.config, rag_logger)

        self.qa_chain: Runnable[Any, Any] | None = None
        self._chain_lock = threading.Lock()
        self._initialized = True
        rag_logger.info("ChatRAGPipeline instance setup complete")

    def _initialize_qa_chain(self):
        """Thread-safe initialization of the QA chain."""
        if self.qa_chain is not None:
            return

        with self._chain_lock:
            if self.qa_chain is not None:
                return

            rag_logger.info("Initializing RAG QA chain")

            # Configure retrieval prompt for history awareness
            retriever_prompt = ChatPromptTemplate.from_messages(
                [
                    MessagesPlaceholder(variable_name="chat_history"),
                    ("human", "{input}"),
                    (
                        "human",
                        (
                            "given the above conversation, generate a search query "
                            "to lookup content important for the conversation."
                        ),
                    ),
                ]
            )
            # Initialize vector database and retriever
            vector_database = self.vectorstore_manager.get_vectorstore()
            base_retriever = vector_database.as_retriever()
            base_retriever.search_kwargs["k"] = self.config.vectorstore.retrieval_k

            # Initialize language model
            language_model = self.model_provider.get_language_model()

            # Create history-aware retriever
            history_aware_retriever = create_history_aware_retriever(
                llm=language_model, retriever=base_retriever, prompt=retriever_prompt
            )

            system_prompt = render_chat_system_prompt(
                self.config.chat_system_prompt, self.config.candidate.name
            )

            response_prompt = ChatPromptTemplate.from_messages(
                [
                    ("system", system_prompt),
                    MessagesPlaceholder(variable_name="chat_history"),
                    ("human", "{input}"),
                ]
            )

            # Create document processing chain
            document_chain = create_stuff_documents_chain(
                language_model, response_prompt
            )

            def start_answer(documents: list[Any]) -> list[Any]:
                report("retrieval", "completed")
                report("answer", "active")
                return documents

            # Create complete retrieval chain
            base_qa_chain = create_retrieval_chain(
                history_aware_retriever | RunnableLambda(start_answer), document_chain
            )

            # Add input and output validation
            def validate_input(payload: dict[str, Any]) -> dict[str, Any]:
                # Operator-supplied project names must not trip visitor input rules.
                visitor_text = payload.get("visitor_text", payload["input"])
                self.query_validator.validate_query_input(visitor_text)
                report("retrieval", "active")
                return payload

            input_validator = RunnableLambda(validate_input)
            output_validator = RunnableLambda(
                lambda x: {
                    **x,
                    "answer": self.query_validator.validate_response_output(
                        x["answer"]
                    ),
                }
            )

            self.qa_chain = input_validator | base_qa_chain | output_validator
            rag_logger.info("RAG QA chain initialization completed")

    @langsmith.traceable(
        run_type="llm", name="Chat Completion", tags=["chatcv", "rag"], metadata={}
    )
    def get_completion(
        self,
        query: str,
        user_metadata: dict[str, Any] | None = None,
        *,
        conversation: Conversation | None = None,
        expected_revision: int | None = None,
        reservation: Generation | None = None,
        question: Question | None = None,
        request_id: str | None = None,
    ) -> dict[str, Any]:
        """
        Process chat query and return response with conversation history.

        Args:
            query (str): User query string
            user_metadata (Optional[Dict]): Additional user context
            conversation: Caller-owned context; omitted calls are stateless.
            expected_revision: Context version fixed at request admission.
            question: Typed submission; its text is validated without added context.

        Returns:
            Dict[str, Any]: Response containing answer and sources

        Raises:
            QueryRejected: If a typed question fails input validation.
        """
        rag_logger.info(f"Processing chat query, length: {len(query)}")
        revision, current_history = (
            conversation.snapshot(expected_revision=expected_revision)
            if conversation
            else (0, [])
        )
        self._initialize_qa_chain()
        chain = self.qa_chain
        if chain is None:
            raise RuntimeError("RAG QA chain was not initialized")

        # Add user metadata to LangSmith tracing
        current_run = langsmith.get_current_run_tree()
        if current_run and user_metadata:
            current_run.metadata["user_metadata"] = user_metadata

        try:
            # Process query through RAG pipeline
            result = chain.invoke(
                {
                    "input": query,
                    "chat_history": current_history,
                    "visitor_text": question.text if question else query,
                }
            )

            report("answer", "completed")
            if conversation is not None:
                sources = public_sources(result.get("context", []))
                if question and not sources:
                    result = {
                        **result,
                        "answer": "The retrieved documents do not provide evidence for this question.",
                    }
                turn = Turn(
                    type="answer",
                    request_id=request_id or str(uuid4()),
                    project_id=question.project_id if question else None,
                    question=question.text if question else query,
                    client_message_id=question.client_message_id if question else None,
                    text=result["answer"],
                    sources=sources,
                )
                if reservation is None:
                    conversation.append_turn(query, turn, revision=revision)
                else:
                    report("history", "active")
                    reservation.commit(conversation, query, turn)
                    report("history", "completed")

            rag_logger.info("Chat completion processed successfully")
            return {
                "answer": result,
                "sources": result.get("context", []),
                "completed": True,
                **({"turn": turn} if question and conversation else {}),
            }

        except ConversationReset:
            raise
        except ValueError as validation_error:
            rag_logger.warning(f"Query validation failed: {validation_error!s}")
            if question and isinstance(validation_error, QueryRejected):
                raise
            return {
                "answer": {"answer": str(validation_error)},
                "sources": [],
                "completed": False,
            }
        except Exception:
            rag_logger.exception("Unexpected error in chat completion")
            formatted_fallback = self.config.chat_fallback_response.format(
                candidate_name=self.config.candidate.name
            )
            return {
                "answer": {"answer": formatted_fallback},
                "sources": [],
                "completed": False,
            }


def get_chat_pipeline() -> ChatRAGPipeline:
    """Get thread-safe ChatRAGPipeline instance."""
    rag_logger.info("get_chat_pipeline invoked")
    return ChatRAGPipeline()


def get_chat_completion(
    query: str,
    user_metadata: dict[str, Any] | None = None,
    *,
    conversation: Conversation | None = None,
    generation: Generation | None = None,
    question: Question | None = None,
    request_id: str | None = None,
) -> dict[str, Any]:
    """Get chat completion using thread-safe pipeline."""
    rag_logger.info("get_chat_completion invoked")
    if conversation is None:
        return get_chat_pipeline().get_completion(query, user_metadata)
    reservation = generation or conversation.reserve_generation()
    with reservation.running() as revision:
        pipeline = get_chat_pipeline()
        return pipeline.get_completion(
            query,
            user_metadata,
            conversation=conversation,
            expected_revision=revision,
            reservation=reservation,
            question=question,
            request_id=request_id,
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="ChatCV RAG Pipeline Management")
    parser.add_argument(
        "--ingest",
        action="store_true",
        help="Initialize vector database with document ingestion",
    )
    args = parser.parse_args()

    if args.ingest:
        rag_logger.info("Initializing vector database...")
        pipeline = get_chat_pipeline()
        pipeline.vectorstore_manager.get_vectorstore()
        rag_logger.info("Vector database initialization complete.")
    else:
        rag_logger.info(
            "No action specified. Use --ingest to build the vector database."
        )
