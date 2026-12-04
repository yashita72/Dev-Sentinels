from app.rag.chunker import CodeChunker
from app.rag.models import LoadedFile
from app.rag.retriever import BM25Retriever, DiffQueryExtractor


def test_bm25_retrieves_cross_file_callers_and_tests():
    files = [
        LoadedFile(
            path="app/pricing.py",
            language="python",
            size_bytes=100,
            content=(
                "def calculate_discount(price: float, rate: float) -> float:\n"
                "    return price * (1.0 - rate)\n"
            ),
        ),
        LoadedFile(
            path="app/checkout.py",
            language="python",
            size_bytes=120,
            content=(
                "from app.pricing import calculate_discount\n\n"
                "def process_order(total: float) -> float:\n"
                "    return calculate_discount(total, 0.1)\n"
            ),
        ),
        LoadedFile(
            path="tests/test_pricing.py",
            language="python",
            size_bytes=120,
            content=(
                "from app.pricing import calculate_discount\n\n"
                "def test_discount():\n"
                "    assert calculate_discount(100.0, 0.2) == 80.0\n"
            ),
        ),
        LoadedFile(
            path="app/unrelated.py",
            language="python",
            size_bytes=80,
            content=(
                "def format_timestamp(ts: int) -> str:\n"
                "    return str(ts)\n"
            ),
        ),
    ]

    chunks = CodeChunker().chunk_files(files)
    retriever = BM25Retriever()
    retriever.index(chunks)

    diff = (
        "diff --git a/app/pricing.py b/app/pricing.py\n"
        "--- a/app/pricing.py\n"
        "+++ b/app/pricing.py\n"
        "@@ -1,2 +1,2 @@ def calculate_discount(price: float, rate: float) -> float:\n"
        "-def calculate_discount(price: float, rate: float) -> float:\n"
        "+def calculate_discount(price: float, rate: float, vip: bool = False) -> float:\n"
        "     return price * (1.0 - rate)\n"
    )
    query = DiffQueryExtractor.extract(diff)
    results = retriever.retrieve(query, top_k=5)

    returned_paths = [r.chunk.file_path for r in results]
    assert "app/checkout.py" in returned_paths
    assert "tests/test_pricing.py" in returned_paths
    assert "app/unrelated.py" not in returned_paths
