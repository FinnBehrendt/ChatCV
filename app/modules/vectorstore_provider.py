import hashlib
import json
import logging
import os
import re

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import AppConfig
from app.modules.guardrails import InputValidator
from app.modules.model_provider import ModelProvider


def _passage_id(chunk: Document) -> str:
    """Identify the same text at the same location across independent indexes."""
    meta = chunk.metadata
    location = (meta["source"], meta.get("page"), meta["start_index"])
    return hashlib.sha256(
        json.dumps((*location, chunk.page_content)).encode()
    ).hexdigest()


class VectorStoreManager:
    """Manages vector database setup and retrieval."""

    def __init__(
        self,
        config: AppConfig,
        model_provider: ModelProvider | None,
        logger: logging.Logger,
    ) -> None:
        """
        Initialize the VectorStoreManager.

        Args:
            config (AppConfig): Application configuration object.
            model_provider (Optional[ModelProvider]): Model provider instance or None.
            logger (logging.Logger): Logger instance for logging.
        """
        self.config = config
        self.model_provider = model_provider or ModelProvider(config, logger)
        self.logger = logger
        self.index_id: str | None = None

    def get_vectorstore(self) -> Chroma:
        """Reuse embeddings only for the same passages and embedding settings."""
        embedding = self.config.embedding
        documents = DocumentHandler(self.config, self.logger).load_documents()
        chunks = RecursiveCharacterTextSplitter(
            chunk_size=embedding.chunk_size,
            chunk_overlap=embedding.chunk_overlap,
            add_start_index=True,
        ).split_documents(documents)
        if not chunks:
            raise ValueError("No documents to index")

        ids = [_passage_id(chunk) for chunk in chunks]
        provider = embedding.provider.strip().lower()
        identity = {
            "provider": provider,
            "model": embedding.model,
            "endpoint": (
                self.config.ollama.endpoint
                if provider == "ollama"
                else embedding.base_url
            ),
            "chunk_size": embedding.chunk_size,
            "chunk_overlap": embedding.chunk_overlap,
            "passages": ids,
        }
        self.index_id = hashlib.sha256(
            json.dumps(identity, sort_keys=True).encode()
        ).hexdigest()
        store = Chroma(
            collection_name=f"chatcv-{self.index_id}",
            persist_directory=self.config.data.vector_db_path,
            embedding_function=self.model_provider.get_embedding_model(),
        )
        # Upsert deterministic IDs so interrupted or concurrent builds cannot append duplicates.
        if set(store.get(include=[])["ids"]) != set(ids):
            store.add_documents(chunks, ids=ids)
        return store


class DocumentHandler:
    """Handles document content extraction and text processing."""

    def __init__(self, config: AppConfig, logger: logging.Logger) -> None:
        """
        Initialize the DocumentHandler.

        Args:
            config (AppConfig): Application configuration object.
            logger (logging.Logger): Logger instance for logging.
        """
        self.config = config
        self.logger = logger
        self.validator = InputValidator(config, logger)

    def get_cv_content(self) -> str:
        """
        Extract complete CV content as a single concatenated string.

        Returns:
            str: Concatenated CV content.
        """
        try:
            cv_loader = PyPDFLoader(self.config.data.cv_path)
            cv_documents = cv_loader.load()
            self.logger.info(f"Loaded {len(cv_documents)} CV document pages")
        except Exception:
            self.logger.exception("Failed to load CV document")
            return ""

        cv_content = [doc.page_content for doc in cv_documents if doc.page_content]

        if not cv_content:
            self.logger.warning("CV document appears to be empty or unreadable.")

        return " ".join(cv_content)

    def process_text(self, text: str) -> Document:
        """
        Process plain text job description into a Document object.

        Args:
            text (str): Raw job description text.

        Returns:
            Document: Processed job description document.

        Raises:
            ValueError: If text is empty or too short.
        """
        min_length = self.config.security.min_job_text_length

        if not text or len(text.strip()) < min_length:
            error_msg = f"Job description text must be at least {min_length} characters"
            self.logger.error(error_msg)
            raise ValueError(error_msg)

        # validate if text contains disallowed HTML tags or event handlers
        self.validator.validate_job_text(text)

        # Clean and normalize text
        cleaned_text = re.sub(r"\s+", " ", text.strip())

        self.logger.info(f"Processed job description text, length: {len(cleaned_text)}")
        self.logger.debug("Job description metadata source: text_input")

        return Document(
            page_content=cleaned_text,
            metadata={"source": "text_input", "type": "job_description"},
        )

    def load_documents(self) -> list[Document]:
        """
        Load the CV and optional About Me document for indexing and summaries.

        Returns:
            List[Document]: Combined and annotated document list.
        """
        self.logger.info("Loading documents for summary generation")

        try:
            # Load CV (PDF)
            cv_loader = PyPDFLoader(self.config.data.cv_path)
            docs_cv = cv_loader.load()
            self.logger.info(f"Loaded {len(docs_cv)} CV documents")
            for doc in docs_cv:
                doc.metadata["source"] = "cv"
        except Exception:
            self.logger.exception("Failed to load CV documents")
            docs_cv = []

        docs_about = []
        about_me_path = self.config.data.about_me_path
        if os.path.exists(about_me_path):
            try:
                about_loader = TextLoader(about_me_path)
                docs_about = about_loader.load()
                self.logger.info(f"Loaded {len(docs_about)} About Me documents")
                for doc in docs_about:
                    doc.metadata["source"] = "about_me"
            except Exception:
                self.logger.exception("Failed to load About Me documents")
                docs_about = []
        else:
            self.logger.warning(f"About Me document not found at path: {about_me_path}")

        total_docs = len(docs_cv) + len(docs_about)
        self.logger.info(
            f"Loaded {total_docs} documents ({len(docs_cv)} CV, {len(docs_about)} about)"
        )

        return docs_cv + docs_about
