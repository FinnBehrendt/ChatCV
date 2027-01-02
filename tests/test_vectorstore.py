import logging
from pathlib import Path

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from pytest_mock import MockerFixture

from app.config import AppConfig, DataPaths, EmbeddingConfig
from app.modules.model_provider import ModelProvider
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
    logger = logging.getLogger(__name__)
    provider = ModelProvider(settings, logger)
    mocker.patch.object(
        provider, "get_embedding_model", return_value=DeterministicFakeEmbedding(size=8)
    )
    return VectorStoreManager(settings, provider, logger)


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


@pytest.mark.parametrize(
    ("provider", "url", "equivalent"),
    [
        ("openai", None, "https://ignored.invalid"),
        ("openai_compatible", "http://model.test/v1", "http://model.test/v1/"),
    ],
)
def test_index_uses_effective_embedding_endpoint(
    manager: VectorStoreManager, provider: str, url: str | None, equivalent: str
):
    embedding = manager.config.embedding
    embedding.provider = provider
    embedding.base_url = url
    manager.get_vectorstore()
    original_id = manager.index_id
    embedding.base_url = equivalent
    manager.get_vectorstore()
    assert manager.index_id == original_id


def test_reopen_skips_parsing_splitting_and_embedding(
    manager: VectorStoreManager, mocker: MockerFixture
):
    original = manager.get_vectorstore().get()["ids"]
    reopened = VectorStoreManager(
        manager.config, manager.model_provider, manager.logger
    )
    for method in (
        "app.modules.vectorstore_provider.PyPDFLoader.load",
        "app.modules.vectorstore_provider.TextLoader.load",
        "app.modules.vectorstore_provider.RecursiveCharacterTextSplitter.split_text",
        "langchain_core.embeddings.DeterministicFakeEmbedding.embed_documents",
    ):
        mocker.patch(method, side_effect=AssertionError(method))
    assert reopened.get_vectorstore().get()["ids"] == original


def test_file_contents_select_the_index(manager: VectorStoreManager, tmp_path: Path):
    manager.get_vectorstore()
    original_id = manager.index_id
    copy = tmp_path / "copy.pdf"
    copy.write_bytes(Path(manager.config.data.cv_path).read_bytes())
    manager.config.data.cv_path = str(copy)
    manager.get_vectorstore()
    assert manager.index_id == original_id

    # Different PDF bytes, identical extracted text.
    with copy.open("ab") as pdf:
        pdf.write(b"\n% metadata changed\n")
    manager.get_vectorstore()
    assert manager.index_id != original_id

    Path(manager.config.data.about_me_path).unlink()
    assert not manager.get_vectorstore().get(where={"source": "about_me"})["ids"]


def test_parser_failure_does_not_cache_a_partial_index(
    manager: VectorStoreManager, mocker: MockerFixture
):
    parser = mocker.patch(
        "app.modules.vectorstore_provider.TextLoader.load",
        side_effect=ValueError("bad text"),
    )
    with pytest.raises(ValueError, match="bad text"):
        manager.get_vectorstore()
    mocker.stop(parser)
    assert manager.get_vectorstore().get(where={"source": "about_me"})["ids"]


def test_incomplete_collection_is_repaired(manager: VectorStoreManager):
    store = manager.get_vectorstore()
    ids = store.get()["ids"]
    store.delete(ids=ids[:1])
    assert set(manager.get_vectorstore().get()["ids"]) == set(ids)


@pytest.mark.parametrize("overlap", [0, 20])
def test_passage_ids_survive_reindexing_and_distinguish_repeated_text(
    manager: VectorStoreManager, tmp_path: Path, overlap: int
):
    config = manager.config
    config.embedding.chunk_size = 35
    config.embedding.chunk_overlap = overlap
    Path(config.data.about_me_path).write_text("Python developer.\n\n" * 3)
    first = manager.get_vectorstore().get(where={"source": "about_me"})
    assert len(set(first["documents"])) < len(first["ids"])
    text = Path(config.data.about_me_path).read_text()
    for content, meta in zip(first["documents"], first["metadatas"], strict=True):
        start = meta["start_index"]
        assert text[start : start + len(content)] == content
    assert sorted(m["start_index"] for m in first["metadatas"]) == [0, 19, 38]

    config.data.vector_db_path = str(tmp_path / "fresh")
    config.embedding.model = "different-embedding"
    rebuilt = manager.get_vectorstore().get(where={"source": "about_me"})
    assert set(rebuilt["ids"]) == set(first["ids"])
    Path(config.data.about_me_path).write_text("Different content")
    changed = manager.get_vectorstore().get(where={"source": "about_me"})
    assert set(changed["ids"]).isdisjoint(first["ids"])


def test_parallel_cold_index_is_ingested_once(manager, mocker):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier, BrokenBarrierError

    start = Barrier(2)
    competing = Barrier(2)
    collection = mocker.Mock(metadata={})
    collection.count.return_value = 1
    collection.modify.side_effect = lambda metadata: setattr(
        collection, "metadata", metadata
    )
    mocker.patch.object(
        manager, "_open_collection", return_value=(mocker.Mock(), collection)
    )

    def ingest(*args):
        try:
            competing.wait(timeout=1)
        except BrokenBarrierError:
            pass
        return 1

    writes = mocker.patch.object(manager, "_ingest_documents", side_effect=ingest)

    def open_index(_):
        start.wait(timeout=5)
        return manager.get_vectorstore()

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(open_index, range(2)))
    writes.assert_called_once()
