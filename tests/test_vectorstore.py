import logging
from pathlib import Path

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from pytest_mock import MockerFixture

from app.config import AppConfig, DataPaths, EmbeddingConfig
from app.modules.vectorstore_provider import VectorStoreManager


@pytest.fixture
def manager(tmp_path: Path, mocker: MockerFixture) -> VectorStoreManager:
    about = tmp_path / "about.md"
    about.write_text("Python developer. " * 12)
    settings = AppConfig(
        _env_file=None,
        data=DataPaths(
            cv_path=str(Path(__file__).parents[1] / "data/CV_Demo.pdf"),
            about_me_path=str(about),
            vector_db_path=str(tmp_path / "db"),
        ),
        embedding=EmbeddingConfig(provider="ollama", model="test"),
    )
    provider = mocker.Mock()
    provider.get_embedding_model.return_value = DeterministicFakeEmbedding(size=8)
    return VectorStoreManager(settings, provider, logging.getLogger(__name__))


def test_index_reuse_and_invalidation(
    manager: VectorStoreManager, mocker: MockerFixture
):
    calls = mocker.spy(DeterministicFakeEmbedding, "embed_documents")
    config = manager.config
    original = manager.get_vectorstore()
    original_id = manager.index_id
    config.vectorstore.retrieval_k = 2
    config.llm.model = "other-chat"
    assert manager.get_vectorstore().get()["ids"] == original.get()["ids"]
    assert manager.index_id == original_id
    assert calls.call_count == 1

    config.embedding.chunk_size = 600
    shorter = manager.get_vectorstore()
    assert len(shorter.get()["ids"]) > len(original.get()["ids"])
    assert max(map(len, shorter.get()["documents"])) <= 600
    assert manager.index_id != original_id

    config.embedding.chunk_overlap = 50
    manager.get_vectorstore()
    config.embedding.model = "other-embedding"
    manager.get_vectorstore()
    Path(config.data.about_me_path).write_text("Updated biography")
    updated = manager.get_vectorstore()
    assert "Updated biography" in updated.get()["documents"]
    assert "Updated biography" not in original.get()["documents"]
    assert calls.call_count == 5


def test_incomplete_collection_is_repaired(manager: VectorStoreManager):
    store = manager.get_vectorstore()
    ids = store.get()["ids"]
    store.delete(ids=ids[:1])
    assert set(manager.get_vectorstore().get()["ids"]) == set(ids)


def test_passage_ids_survive_reindexing_and_distinguish_repeated_text(
    manager: VectorStoreManager, tmp_path: Path
):
    config = manager.config
    config.embedding.chunk_size = 35
    config.embedding.chunk_overlap = 0
    first = manager.get_vectorstore().get(where={"source": "about_me"})
    assert len(set(first["documents"])) < len(first["ids"])
    text = Path(config.data.about_me_path).read_text()
    for content, meta in zip(first["documents"], first["metadatas"], strict=True):
        start = meta["start_index"]
        assert text[start : start + len(content)] == content
    assert len({m["start_index"] for m in first["metadatas"]}) == len(first["ids"])

    config.data.vector_db_path = str(tmp_path / "fresh")
    config.embedding.model = "different-embedding"
    rebuilt = manager.get_vectorstore().get(where={"source": "about_me"})
    assert set(rebuilt["ids"]) == set(first["ids"])
    Path(config.data.about_me_path).write_text("Different content")
    changed = manager.get_vectorstore().get(where={"source": "about_me"})
    assert set(changed["ids"]).isdisjoint(first["ids"])
