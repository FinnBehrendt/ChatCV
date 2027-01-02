import hashlib
import json
import logging
import os
import re
from threading import Lock

import chromadb
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import AppConfig
from app.modules.guardrails import InputValidator
from app.modules.model_provider import ModelProvider

# Chat and job matching have separate managers but share the local collection.
_index_lock = Lock()


def _file_digest(path: str) -> str:
    with open(path, "rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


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
        """Open the matching collection and only ingest missing or incomplete data."""
        with _index_lock:
            index_id = self._compute_index_id()
            store, collection = self._open_collection(index_id)
            expected = (collection.metadata or {}).get("passage_count")
            if not expected or collection.count() != expected:
                count = self._ingest_documents(store, index_id)
                # Publish completeness only after all embedding batches succeeded.
                collection.modify(metadata={"passage_count": count})
            self.index_id = index_id
            return store

    def _open_collection(self, index_id: str) -> tuple[Chroma, chromadb.Collection]:
        name = f"chatcv-{index_id}"
        client = chromadb.PersistentClient(path=self.config.data.vector_db_path)
        store = Chroma(
            client=client,
            collection_name=name,
            embedding_function=self.model_provider.get_embedding_model(),
        )
        collection = client.get_collection(name, embedding_function=None)
        return store, collection

    def _compute_index_id(self) -> str:
        data = self.config.data
        embedding = self.config.embedding
        provider = embedding.provider.strip().lower()
        identity = {
            "schema": 2,  # Bump when parsing or splitting semantics change.
            "cv": _file_digest(data.cv_path),
            "about_me": (
                _file_digest(data.about_me_path)
                if os.path.exists(data.about_me_path)
                else None
            ),
            "provider": provider,
            "model": embedding.model,
            "endpoint": self.model_provider.embedding_endpoint,
            "chunk_size": embedding.chunk_size,
            "chunk_overlap": embedding.chunk_overlap,
        }
        return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()

    def _ingest_documents(self, store: Chroma, index_id: str) -> int:
        handler = DocumentHandler(self.config, self.logger)
        documents = handler.load_documents(strict=True)
        overlap = self.config.embedding.chunk_overlap
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.config.embedding.chunk_size, chunk_overlap=overlap
        )
        chunks = []
        for doc in documents:
            offset = 0
            for text in splitter.split_text(doc.page_content):
                start = doc.page_content.find(text, offset)
                if start < 0:
                    raise ValueError("Cannot locate passage in source document")
                chunks.append(
                    Document(
                        page_content=text,
                        metadata={**doc.metadata, "start_index": start},
                    )
                )
                # A short repeated passage can be smaller than the overlap.
                offset = start + max(1, len(text) - overlap)
        if not chunks:
            raise ValueError("No documents to index")
        if self._compute_index_id() != index_id:
            raise RuntimeError("Index inputs changed during ingestion")
        store.add_documents(chunks, ids=[_passage_id(chunk) for chunk in chunks])
        return len(chunks)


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

    def load_documents(self, *, strict: bool = False) -> list[Document]:
        """Allow partial summaries, but never cache a partially parsed corpus."""
        documents: list[Document] = []
        data = self.config.data
        for source, loader, path in (
            ("cv", PyPDFLoader, data.cv_path),
            ("about_me", TextLoader, data.about_me_path),
        ):
            if source == "about_me" and not os.path.exists(path):
                continue
            try:
                pages = loader(path).load()
            except Exception:
                if strict:
                    raise
                self.logger.exception("Failed to load %s", source)
                continue
            for page in pages:
                page.metadata["source"] = source
            documents.extend(pages)
        return documents
