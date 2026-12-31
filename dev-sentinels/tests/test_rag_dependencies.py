import ast
import inspect

from app.rag.chunker import CodeChunker
from app.rag.dependencies import (
    CallSite,
    DependencyAnalyzer,
    _extract_signature,
    _is_call_compatible,
)
from app.rag.models import LoadedFile


def test_dependency_analyzer_detects_incompatible_signature_change():
    files = [
        LoadedFile(
            path="app/pricing.py",
            language="python",
            size_bytes=120,
            content=(
                "def calculate_discount(price: float, rate: float, vip: bool) -> float:\n"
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
                "    assert calculate_discount(100.0, 0.2, False) == 80.0\n"
            ),
        ),
    ]
    diff = (
        "diff --git a/app/pricing.py b/app/pricing.py\n"
        "--- a/app/pricing.py\n"
        "+++ b/app/pricing.py\n"
        "@@ -1,2 +1,2 @@\n"
        "-def calculate_discount(price: float, rate: float) -> float:\n"
        "+def calculate_discount(price: float, rate: float, vip: bool) -> float:\n"
        "     return price * (1.0 - rate)\n"
    )

    chunks = CodeChunker().chunk_files(files)
    report = DependencyAnalyzer().analyze(files, chunks, diff)

    mismatches = [f for f in report.findings if f.kind == "signature_mismatch"]
    assert len(mismatches) == 1
    assert mismatches[0].confidence == "confirmed"
    assert mismatches[0].source_file == "app/checkout.py"
    assert mismatches[0].source_line == 4
    assert "omits required parameter(s): vip" in mismatches[0].summary
    assert any("tests/test_pricing.py" in t for t in report.related_tests)


def test_dependency_analyzer_detects_renamed_or_removed_symbol():
    files = [
        LoadedFile(
            path="app/auth.py",
            language="python",
            size_bytes=80,
            content="def verify_session(token: str) -> bool:\n    return bool(token)\n",
        ),
        LoadedFile(
            path="app/routes.py",
            language="python",
            size_bytes=100,
            content=(
                "from app.auth import verify_token\n\n"
                "def endpoint(tok: str) -> bool:\n"
                "    return verify_token(tok)\n"
            ),
        ),
    ]
    diff = (
        "diff --git a/app/auth.py b/app/auth.py\n"
        "--- a/app/auth.py\n"
        "+++ b/app/auth.py\n"
        "@@ -1,2 +1,2 @@\n"
        "-def verify_token(token: str) -> bool:\n"
        "+def verify_session(token: str) -> bool:\n"
        "     return bool(token)\n"
    )

    chunks = CodeChunker().chunk_files(files)
    report = DependencyAnalyzer().analyze(files, chunks, diff)

    removed_refs = [f for f in report.findings if f.kind == "renamed_or_removed_reference"]
    assert len(removed_refs) == 1
    assert removed_refs[0].confidence == "confirmed"
    assert removed_refs[0].symbol == "verify_token"
    assert removed_refs[0].source_file == "app/routes.py"


def test_dependency_analyzer_marks_ambiguous_references_as_heuristic():
    files = [
        LoadedFile(
            path="app/a.py",
            language="python",
            size_bytes=60,
            content="def compute(x: int) -> int:\n    return x + 1\n",
        ),
        LoadedFile(
            path="app/b.py",
            language="python",
            size_bytes=60,
            content="def compute(x: int) -> int:\n    return x * 2\n",
        ),
        LoadedFile(
            path="app/caller.py",
            language="python",
            size_bytes=80,
            content="def run(fn_owner):\n    return compute(5)\n",
        ),
    ]
    diff = (
        "diff --git a/app/a.py b/app/a.py\n"
        "--- a/app/a.py\n"
        "+++ b/app/a.py\n"
        "@@ -1,2 +1,2 @@\n"
        "-def compute(x: int) -> int:\n"
        "+def compute(x: int, y: int) -> int:\n"
        "     return x + 1\n"
    )

    chunks = CodeChunker().chunk_files(files)
    report = DependencyAnalyzer().analyze(files, chunks, diff)

    ambiguous = [f for f in report.findings if f.kind == "ambiguous_reference"]
    assert len(ambiguous) == 1
    assert ambiguous[0].confidence == "heuristic"
    assert ambiguous[0].source_file == "app/caller.py"


def test_dependency_analyzer_skips_shadowed_and_disjoint_aliased_calls():
    files = [
        LoadedFile(
            path="app/pricing.py",
            language="python",
            size_bytes=80,
            content="def calc(x: int, y: int) -> int:\n    return x + y\n",
        ),
        LoadedFile(
            path="app/local_shadow.py",
            language="python",
            size_bytes=80,
            content="def calc(x: int) -> int:\n    return x\n\ndef run():\n    return calc(1)\n",
        ),
        LoadedFile(
            path="app/disjoint_alias.py",
            language="python",
            size_bytes=90,
            content="from app.other import helper as calc\n\ndef run():\n    return calc(1)\n",
        ),
    ]
    diff = (
        "diff --git a/app/pricing.py b/app/pricing.py\n"
        "--- a/app/pricing.py\n"
        "+++ b/app/pricing.py\n"
        "@@ -1,2 +1,2 @@\n"
        "-def calc(x: int) -> int:\n"
        "+def calc(x: int, y: int) -> int:\n"
        "     return x\n"
    )
    chunks = CodeChunker().chunk_files(files)
    report = DependencyAnalyzer().analyze(files, chunks, diff)
    assert report.findings == []


def _parse_sig(src: str):
    tree = ast.parse(src)
    return _extract_signature(tree.body[0], "mod.py")


def _parse_call(call_src: str) -> CallSite:
    node = ast.parse(call_src, mode="eval").body
    assert isinstance(node, ast.Call)
    return CallSite(
        callee_name="foo",
        file_path="caller.py",
        line=1,
        positional_count=sum(1 for a in node.args if not isinstance(a, ast.Starred)),
        keyword_names=frozenset(kw.arg for kw in node.keywords if kw.arg is not None),
        has_starred=any(isinstance(a, ast.Starred) for a in node.args),
        has_double_starred=any(kw.arg is None for kw in node.keywords),
        is_attribute_call=False,
    )


def test_is_call_compatible_with_keyword_only_and_positional_binding():
    sig = _parse_sig("def foo(x, y, *, z):\n    return x + y + z\n")

    assert _is_call_compatible(sig, _parse_call("foo(1, z=3)")) is not None
    assert _is_call_compatible(sig, _parse_call("foo(1, 2, z=3)")) is None
    assert _is_call_compatible(sig, _parse_call("foo(1, y=2, z=3)")) is None
    assert _is_call_compatible(sig, _parse_call("foo(x=1, y=2, z=3)")) is None
    assert _is_call_compatible(sig, _parse_call("foo(1, 2)")) is not None
    assert _is_call_compatible(sig, _parse_call("foo(1, x=2, z=3)")) is not None


def test_is_call_compatible_posonly_defaults_and_variadics():
    posonly_sig = _parse_sig("def bar(a, /, b, c=1):\n    return a + b + c\n")
    assert _is_call_compatible(posonly_sig, _parse_call("bar(1, 2)")) is None
    assert _is_call_compatible(posonly_sig, _parse_call("bar(1, b=2, c=3)")) is None
    assert _is_call_compatible(posonly_sig, _parse_call("bar(a=1, b=2)")) is not None
    assert _is_call_compatible(posonly_sig, _parse_call("bar(1)")) is not None

    varargs_sig = _parse_sig("def baz(a, *args, b=1):\n    return a\n")
    assert _is_call_compatible(varargs_sig, _parse_call("baz(1, 2, 3)")) is None
    assert _is_call_compatible(varargs_sig, _parse_call("baz()")) is not None

    varkw_sig = _parse_sig("def qux(a, **kwargs):\n    return a\n")
    assert _is_call_compatible(varkw_sig, _parse_call("qux(1, extra=2)")) is None
    assert _is_call_compatible(varkw_sig, _parse_call("qux(extra=2)")) is not None

    # Conservative handling of dynamic *args / **kwargs unpacking
    assert _is_call_compatible(posonly_sig, _parse_call("bar(*items)")) is None
    assert _is_call_compatible(posonly_sig, _parse_call("bar(1, **kw)")) is None


def test_is_call_compatible_matches_inspect_signature_bind():
    cases = [
        (
            "def f(a, /, **kw): return a, kw",
            [("f(1, a=2)", (), {"a": 2}), ("f(a=2)", (), {"a": 2}), ("f(1, b=3)", (1,), {"b": 3})],
        ),
        (
            "def f(a=1, *, b): return a, b",
            [
                ("f(b=2)", (), {"b": 2}),
                ("f(1)", (1,), {}),
                ("f()", (), {}),
                ("f(1, b=2)", (1,), {"b": 2}),
            ],
        ),
        (
            "def f(a, *args, **kwargs): return a",
            [("f(1, a=2)", (1,), {"a": 2}), ("f(1, 2, b=3)", (1, 2), {"b": 3}), ("f()", (), {})],
        ),
    ]
    # Note: for `f(1, a=2)` above, positional_count is 1, so supply (1,) and {'a': 2} to bind()
    cases[0] = (
        "def f(a, /, **kw): return a, kw",
        [("f(1, a=2)", (1,), {"a": 2}), ("f(a=2)", (), {"a": 2}), ("f(1, b=3)", (1,), {"b": 3})],
    )

    for func_src, call_specs in cases:
        ns: dict[str, object] = {}
        exec(func_src, ns)  # noqa: S102 - synthetic test-only signature
        py_sig = inspect.signature(ns["f"])  # type: ignore[arg-type]
        ast_sig = _parse_sig(func_src)

        for call_src, pos_vals, kw_vals in call_specs:
            try:
                py_sig.bind(*pos_vals, **kw_vals)
                expected_compatible = True
            except TypeError:
                expected_compatible = False

            actual_compatible = _is_call_compatible(ast_sig, _parse_call(call_src)) is None
            assert actual_compatible is expected_compatible, (
                f"Mismatch for {func_src} with {call_src}"
            )
