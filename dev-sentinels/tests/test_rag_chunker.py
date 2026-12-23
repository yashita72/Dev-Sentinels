from app.rag.chunker import CodeChunker
from app.rag.models import LoadedFile


def test_python_ast_chunking_extracts_functions_classes_and_calls():
    code = (
        "import os\n"
        "from app.utils import helper\n\n"
        "DEFAULT_TIMEOUT = 30\n\n"
        "def process_item(item_id):\n"
        "    return helper(item_id)\n\n"
        "class Service:\n"
        "    def run(self):\n"
        "        return process_item(1)\n"
    )
    loaded = LoadedFile(
        path="app/service.py", content=code, language="python", size_bytes=len(code)
    )
    chunks = CodeChunker(max_chunk_lines=40).chunk_file(loaded)

    by_symbol = {c.symbol_name: c for c in chunks}
    assert "process_item" in by_symbol
    assert by_symbol["process_item"].symbol_type == "function"
    assert by_symbol["process_item"].start_line == 6
    assert by_symbol["process_item"].end_line == 7
    assert "helper" in by_symbol["process_item"].calls

    assert "Service" in by_symbol
    assert by_symbol["Service"].symbol_type == "class"
    assert "process_item" in by_symbol["Service"].calls

    assert "service" in by_symbol
    assert by_symbol["service"].symbol_type == "module"
    assert "os" in by_symbol["service"].imports
    assert "app.utils" in by_symbol["service"].imports


def test_large_python_class_splits_into_header_and_methods_without_overlap():
    methods = "\n".join(f"    def method_{i}(self):\n        return {i}\n" for i in range(15))
    code = f"class BigService:\n    version = 1\n\n{methods}"
    loaded = LoadedFile(path="app/big.py", content=code, language="python", size_bytes=len(code))

    chunks = CodeChunker(max_chunk_lines=12).chunk_file(loaded)
    method_chunks = [c for c in chunks if c.symbol_type == "method"]
    assert len(method_chunks) == 15
    assert method_chunks[0].symbol_name == "BigService.method_0"

    # Verify no overlapping line ranges
    sorted_chunks = sorted(chunks, key=lambda c: (c.start_line, c.end_line))
    for prev, curr in zip(sorted_chunks, sorted_chunks[1:]):
        assert prev.end_line < curr.start_line


def test_malformed_python_falls_back_to_line_chunking():
    malformed = "def broken(:\n    pass\n" * 10
    loaded = LoadedFile(
        path="broken.py", content=malformed, language="python", size_bytes=len(malformed)
    )

    chunks = CodeChunker(max_chunk_lines=10).chunk_file(loaded)
    assert len(chunks) == 2
    assert all(c.symbol_type == "block" for c in chunks)
    assert chunks[0].start_line == 1
    assert chunks[0].end_line == 10
    assert chunks[1].start_line == 11
    assert chunks[1].end_line == 20


def test_unsupported_language_uses_line_fallback():
    rust_code = "\n".join(f'fn func_{i}() {{ println!("{i}"); }}' for i in range(25))
    loaded = LoadedFile(
        path="src/lib.rs", content=rust_code, language="rust", size_bytes=len(rust_code)
    )

    chunks = CodeChunker(max_chunk_lines=10).chunk_file(loaded)
    assert len(chunks) == 3
    assert chunks[0].language == "rust"
    assert chunks[0].start_line == 1
    assert chunks[0].end_line == 10
    assert chunks[2].start_line == 21
    assert chunks[2].end_line == 25
