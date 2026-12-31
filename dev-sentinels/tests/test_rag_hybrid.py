from app.rag.cache import RepositoryIndexCache
from app.rag.models import CodeChunk, RetrievalQuery
from app.rag.retriever import BM25Retriever, HybridRetriever


def _chunk(chunk_id: str, file_path: str, content: str) -> CodeChunk:
    return CodeChunk(
        chunk_id=chunk_id,
        file_path=file_path,
        start_line=1,
        end_line=1,
        content=content,
        language="python",
    )


class MockEmbeddings:
    def __init__(self, *, failing_documents: bool = False, failing_query: bool = False) -> None:
        self.failing_documents = failing_documents
        self.failing_query = failing_query
        self.document_batches: list[list[str]] = []

    def embed_documents(self, texts: list[str], *, task_type: str) -> list[list[float]]:
        assert task_type == "RETRIEVAL_DOCUMENT"
        self.document_batches.append(texts)
        if self.failing_documents:
            raise TimeoutError("embedding request timed out")
        vectors = []
        for text in texts:
            if "semantic_b" in text:
                vectors.append([1.0, 0.0])
            elif "negative" in text:
                vectors.append([-1.0, 0.0])
            else:
                vectors.append([0.0, 1.0])
        return vectors

    def embed_query(self, _text: str, *, task_type: str) -> list[float]:
        assert task_type == "RETRIEVAL_QUERY"
        if self.failing_query:
            raise TimeoutError("query embedding request timed out")
        return [1.0, 0.0] if _text else [0.0, 1.0]


def test_hybrid_retrieval_fuses_bm25_and_semantic_rankings():
    chunks = [
        _chunk("bm25-first", "a.py", "search search search negative"),
        _chunk("semantic-first", "b.py", "search semantic_b"),
        *[_chunk(f"noise-{idx}", f"noise_{idx:02}.py", "noise") for idx in range(20)],
    ]
    client = MockEmbeddings()
    retriever = HybridRetriever(embedding_client=client)
    retriever.index(chunks)

    query = RetrievalQuery(raw_diff="find semantically related behavior", keywords=("search",))
    results = retriever.retrieve(query, top_k=2)

    assert [result.chunk.chunk_id for result in results] == ["semantic-first", "bm25-first"]
    assert "bm25_match" in results[0].match_reasons
    assert "semantic_match" in results[0].match_reasons
    assert "semantic_match" in results[1].match_reasons


def test_embedding_lru_reuses_unchanged_chunk_vectors():
    cache = RepositoryIndexCache(max_entries=2)
    unchanged = _chunk("unchanged", "same.py", "stable content")
    added = _chunk("added", "new.py", "new content")
    first_client = MockEmbeddings()
    second_client = MockEmbeddings()

    first = HybridRetriever(
        embedding_client=first_client, embedding_cache=cache.get_chunk_embeddings
    )
    first.index([unchanged])
    second = HybridRetriever(
        embedding_client=second_client, embedding_cache=cache.get_chunk_embeddings
    )
    second.index([unchanged, added])

    assert len(first_client.document_batches[0]) == 1
    assert len(second_client.document_batches[0]) == 1
    assert "new content" in second_client.document_batches[0][0]
    assert all("stable content" not in text for text in second_client.document_batches[0])


def test_embedding_failure_or_timeout_falls_back_to_bm25():
    chunks = [
        _chunk("match", "match.py", "search exact match"),
        _chunk("other", "other.py", "unrelated"),
    ]
    query = RetrievalQuery(raw_diff="search", keywords=("search",))
    expected = BM25Retriever()
    expected.index(chunks)
    expected_results = expected.retrieve(query, top_k=2)

    index_failure = HybridRetriever(embedding_client=MockEmbeddings(failing_documents=True))
    index_failure.index(chunks)
    assert index_failure.retrieve(query, top_k=2) == expected_results

    query_failure = HybridRetriever(embedding_client=MockEmbeddings(failing_query=True))
    query_failure.index(chunks)
    assert query_failure.retrieve(query, top_k=2) == expected_results
