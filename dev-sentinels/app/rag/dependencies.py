"""
Lightweight Best-Effort Dependency Intelligence Engine for Dev-Sentinels.

Uses Python's `ast` module and diff metadata to identify cross-file callers,
imports, associated tests, incompatible function signature changes, and
potentially outdated references after symbol renaming or removal.

Explicitly distinguishes confirmed import-backed relationships from heuristic
name matches and does not claim complete resolution for dynamic Python or
unsupported languages.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Literal, Optional, Sequence

from app.rag.models import CodeChunk, LoadedFile

ConfidenceLevel = Literal["confirmed", "heuristic"]
FindingKind = Literal[
    "signature_mismatch",
    "renamed_or_removed_reference",
    "caller_impact",
    "associated_test",
    "ambiguous_reference",
]

_DIFF_DEF_RE = re.compile(r"^([+-])\s*(?:async\s+)?def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)")
_DIFF_CLASS_RE = re.compile(r"^([+-])\s*class\s+([A-Za-z_][A-Za-z0-9_]*)\b")


@dataclass(frozen=True)
class SymbolSignature:
    """Function signature metadata extracted from Python AST."""

    name: str
    file_path: str
    start_line: int
    end_line: int
    min_positional: int
    max_positional: Optional[int]
    posonly_names: tuple[str, ...] = ()
    pos_or_kw_names: tuple[str, ...] = ()
    kwonly_names: tuple[str, ...] = ()
    required_pos_names: frozenset[str] = frozenset()
    required_kwonly: frozenset[str] = frozenset()
    all_param_names: frozenset[str] = frozenset()
    has_varargs: bool = False
    has_varkw: bool = False


@dataclass(frozen=True)
class CallSite:
    """Call site metadata extracted from Python AST."""

    callee_name: str
    file_path: str
    line: int
    positional_count: int
    keyword_names: frozenset[str]
    has_starred: bool
    has_double_starred: bool
    is_attribute_call: bool


@dataclass(frozen=True)
class DependencyFinding:
    """Evidence-backed dependency finding."""

    kind: FindingKind
    confidence: ConfidenceLevel
    symbol: str
    source_file: str
    source_line: int
    target_file: str
    target_line: int
    summary: str


@dataclass
class DependencyReport:
    """Aggregated dependency analysis results for a repository diff."""

    findings: list[DependencyFinding] = field(default_factory=list)
    related_tests: list[str] = field(default_factory=list)

    def format_for_prompt(self, max_items: int = 15, max_chars: int = 3000) -> str:
        """
        Formats findings into a concise, secret-redacted, budget-bounded
        Markdown block.
        """
        if not self.findings and not self.related_tests:
            return ""
        if max_chars < 200:
            return ""

        from app.rag.context_builder import redact_secrets, sanitize_untrusted_text

        header = '<dependency_analysis trust="best_effort_static_analysis">\n'
        footer = "</dependency_analysis>"
        body_lines: list[str] = []
        current_len = len(header) + len(footer)

        if self.findings:
            intro = "Detected cross-file dependency signals (verify against source):\n"
            body_lines.append(intro)
            current_len += len(intro)
            for finding in self.findings[:max_items]:
                raw_line = (
                    f"- [{finding.confidence.upper()}] ({finding.kind}) `{finding.symbol}`: "
                    f"{finding.summary} "
                    f"(ref: `{finding.source_file}:{finding.source_line}`, "
                    f"target: `{finding.target_file}:{finding.target_line}`)\n"
                )
                redacted_line, _ = redact_secrets(raw_line)
                safe_line, _ = sanitize_untrusted_text(redacted_line)
                if current_len + len(safe_line) > max_chars:
                    break
                body_lines.append(safe_line)
                current_len += len(safe_line)

        if self.related_tests:
            tests_line = (
                f"Associated tests: {', '.join(f'`{t}`' for t in self.related_tests[:10])}\n"
            )
            if current_len + len(tests_line) <= max_chars:
                body_lines.append(tests_line)

        if not body_lines:
            return ""
        return header + "".join(body_lines) + footer


def _module_candidates(file_path: str) -> set[str]:
    """Converts a POSIX file path like `app/pricing.py` to candidate module names."""
    posix = PurePosixPath(file_path)
    if posix.suffix != ".py":
        return set()
    parts = list(posix.with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    candidates: set[str] = set()
    for idx in range(len(parts)):
        candidates.add(".".join(parts[idx:]))
    return candidates


def _extract_signature(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    file_path: str,
) -> SymbolSignature:
    args = node.args
    posonly_names = tuple(a.arg for a in args.posonlyargs)
    pos_or_kw_names = tuple(a.arg for a in args.args)
    all_pos_names = posonly_names + pos_or_kw_names
    n_defaults = len(args.defaults)
    min_pos = max(0, len(all_pos_names) - n_defaults)
    max_pos: Optional[int] = None if args.vararg is not None else len(all_pos_names)
    required_pos = frozenset(all_pos_names[:min_pos])

    kwonly_names = tuple(kw.arg for kw in args.kwonlyargs)
    req_kwonly = frozenset(
        kw.arg for kw, default in zip(args.kwonlyargs, args.kw_defaults) if default is None
    )
    all_names = frozenset(all_pos_names + kwonly_names)
    return SymbolSignature(
        name=node.name,
        file_path=file_path,
        start_line=getattr(node, "lineno", 1),
        end_line=getattr(node, "end_lineno", getattr(node, "lineno", 1)),
        min_positional=min_pos,
        max_positional=max_pos,
        posonly_names=posonly_names,
        pos_or_kw_names=pos_or_kw_names,
        kwonly_names=kwonly_names,
        required_pos_names=required_pos,
        required_kwonly=req_kwonly,
        all_param_names=all_names,
        has_varargs=args.vararg is not None,
        has_varkw=args.kwarg is not None,
    )


def _is_call_compatible(sig: SymbolSignature, call: CallSite) -> Optional[str]:
    """
    Checks if a static call site is incompatible with `sig` using
    parameter-aware Python argument binding rules.
    Returns a human-readable reason string if incompatible, else None.
    """
    if call.has_starred or call.has_double_starred:
        return None  # Dynamic unpacking cannot be statically verified
    if call.is_attribute_call:
        return None  # Attribute calls may bind `self` or belong to another object

    if sig.max_positional is not None and call.positional_count > sig.max_positional:
        return (
            f"caller passes {call.positional_count} positional arg(s), but `{sig.name}` "
            f"accepts at most {sig.max_positional}"
        )

    all_pos_names = sig.posonly_names + sig.pos_or_kw_names
    bound_pos = set(all_pos_names[: call.positional_count])
    pos_or_kw_set = frozenset(sig.pos_or_kw_names)
    allowed_kw_names = pos_or_kw_set | frozenset(sig.kwonly_names)

    # Check duplicate binding of positional-or-keyword parameters
    duplicate = (bound_pos & pos_or_kw_set) & call.keyword_names
    if duplicate:
        dup_list = ", ".join(sorted(duplicate))
        return f"caller passes multiple values for argument(s): {dup_list}"

    if not sig.has_varkw:
        unexpected_kw = call.keyword_names - allowed_kw_names
        if unexpected_kw:
            unexpected_list = ", ".join(sorted(unexpected_kw))
            return f"caller passes unexpected keyword argument(s): {unexpected_list}"

    bound_by_kw = call.keyword_names & allowed_kw_names
    all_bound = bound_pos | bound_by_kw

    missing_pos = sig.required_pos_names - all_bound
    if missing_pos:
        missing_list = ", ".join(sorted(missing_pos))
        return f"caller omits required parameter(s): {missing_list}"

    missing_kwonly = sig.required_kwonly - call.keyword_names
    if missing_kwonly:
        missing_list = ", ".join(sorted(missing_kwonly))
        return f"caller omits required keyword-only parameter(s): {missing_list}"

    return None


class DependencyAnalyzer:
    """
    Analyzes Python AST definitions, imports, calls, and diff changes to
    surface cross-file impact and potential breaking changes.
    """

    def analyze(
        self,
        files: Sequence[LoadedFile],
        chunks: Sequence[CodeChunk],
        diff_text: str,
    ) -> DependencyReport:
        signatures_by_name: dict[str, list[SymbolSignature]] = {}
        calls_by_name: dict[str, list[CallSite]] = {}
        # file_path -> {imported_symbol_or_alias: set_of_module_names}
        imports_by_file: dict[str, dict[str, set[str]]] = {}
        # file_path -> set of top-level function/class names defined locally (shadowing check)
        local_defs_by_file: dict[str, set[str]] = {}

        for f in files:
            if f.language != "python":
                continue
            try:
                tree = ast.parse(f.content)
            except SyntaxError:
                continue

            file_imports: dict[str, set[str]] = {}
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        name = alias.asname or alias.name.split(".")[0]
                        file_imports.setdefault(name, set()).add(alias.name)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    for alias in node.names:
                        name = alias.asname or alias.name
                        file_imports.setdefault(name, set()).add(node.module)
                elif isinstance(node, ast.Call):
                    callee = None
                    is_attr = False
                    if isinstance(node.func, ast.Name):
                        callee = node.func.id
                    elif isinstance(node.func, ast.Attribute):
                        callee = node.func.attr
                        is_attr = True
                    if callee:
                        has_starred = any(isinstance(a, ast.Starred) for a in node.args)
                        pos_count = sum(1 for a in node.args if not isinstance(a, ast.Starred))
                        has_dkw = any(kw.arg is None for kw in node.keywords)
                        kw_names = frozenset(kw.arg for kw in node.keywords if kw.arg is not None)
                        calls_by_name.setdefault(callee, []).append(
                            CallSite(
                                callee_name=callee,
                                file_path=f.path,
                                line=getattr(node, "lineno", 1),
                                positional_count=pos_count,
                                keyword_names=kw_names,
                                has_starred=has_starred,
                                has_double_starred=has_dkw,
                                is_attribute_call=is_attr,
                            )
                        )

            imports_by_file[f.path] = file_imports

            # Top-level function/class definitions (for signature & shadowing checks)
            local_names: set[str] = set()
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    local_names.add(node.name)
                    sig = _extract_signature(node, f.path)
                    signatures_by_name.setdefault(node.name, []).append(sig)
                elif isinstance(node, ast.ClassDef):
                    local_names.add(node.name)
            local_defs_by_file[f.path] = local_names

        # Parse diff for changed/removed/added definitions per file
        diff_changes = self._parse_diff_definitions(diff_text)
        findings: list[DependencyFinding] = []
        seen_findings: set[tuple[str, str, str, int]] = set()
        related_tests: list[str] = []

        test_chunks = [c for c in chunks if c.is_test]

        for changed_file, info in diff_changes.items():
            changed_mods = _module_candidates(changed_file)
            removed_defs = info["removed_defs"]
            added_defs = info["added_defs"]

            # 1. Check modified signatures (present in both removed and added, or in current AST)
            for sym_name in removed_defs | added_defs:
                current_sigs = [
                    s for s in signatures_by_name.get(sym_name, []) if s.file_path == changed_file
                ]
                all_defs_for_sym = signatures_by_name.get(sym_name, [])

                if not current_sigs and sym_name in removed_defs:
                    # Symbol was removed or renamed in changed_file
                    for call in calls_by_name.get(sym_name, []):
                        if call.file_path == changed_file:
                            continue
                        if self._is_shadowed_or_disjoint_import(
                            imports_by_file.get(call.file_path, {}),
                            sym_name,
                            changed_mods,
                            local_defs_by_file.get(call.file_path, set()),
                        ):
                            continue
                        confirmed = self._is_confirmed_import(
                            imports_by_file.get(call.file_path, {}),
                            sym_name,
                            changed_mods,
                            local_defs_by_file.get(call.file_path, set()),
                        )
                        confidence: ConfidenceLevel = "confirmed" if confirmed else "heuristic"
                        key = ("renamed_or_removed_reference", sym_name, call.file_path, call.line)
                        if key not in seen_findings:
                            seen_findings.add(key)
                            findings.append(
                                DependencyFinding(
                                    kind="renamed_or_removed_reference",
                                    confidence=confidence,
                                    symbol=sym_name,
                                    source_file=call.file_path,
                                    source_line=call.line,
                                    target_file=changed_file,
                                    target_line=1,
                                    summary=(
                                        f"`{sym_name}` was removed or renamed in `{changed_file}`, "
                                        f"but `{call.file_path}:{call.line}` still references it."
                                    ),
                                )
                            )
                    continue

                # Check compatibility against current signature
                for sig in current_sigs:
                    for call in calls_by_name.get(sym_name, []):
                        if call.file_path == changed_file:
                            continue
                        if self._is_shadowed_or_disjoint_import(
                            imports_by_file.get(call.file_path, {}),
                            sym_name,
                            changed_mods,
                            local_defs_by_file.get(call.file_path, set()),
                        ):
                            continue
                        confirmed = self._is_confirmed_import(
                            imports_by_file.get(call.file_path, {}),
                            sym_name,
                            changed_mods,
                            local_defs_by_file.get(call.file_path, set()),
                        )
                        if not confirmed and len(all_defs_for_sym) > 1:
                            key = ("ambiguous_reference", sym_name, call.file_path, call.line)
                            if key not in seen_findings:
                                seen_findings.add(key)
                                findings.append(
                                    DependencyFinding(
                                        kind="ambiguous_reference",
                                        confidence="heuristic",
                                        symbol=sym_name,
                                        source_file=call.file_path,
                                        source_line=call.line,
                                        target_file=sig.file_path,
                                        target_line=sig.start_line,
                                        summary=(
                                            f"`{call.file_path}:{call.line}` calls `{sym_name}`, "
                                            f"which is defined in multiple files without a clear import."
                                        ),
                                    )
                                )
                            continue

                        confidence = "confirmed" if confirmed else "heuristic"
                        mismatch = _is_call_compatible(sig, call)
                        if mismatch:
                            key = ("signature_mismatch", sym_name, call.file_path, call.line)
                            if key not in seen_findings:
                                seen_findings.add(key)
                                findings.append(
                                    DependencyFinding(
                                        kind="signature_mismatch",
                                        confidence=confidence,
                                        symbol=sym_name,
                                        source_file=call.file_path,
                                        source_line=call.line,
                                        target_file=sig.file_path,
                                        target_line=sig.start_line,
                                        summary=mismatch,
                                    )
                                )
                        else:
                            key = ("caller_impact", sym_name, call.file_path, call.line)
                            if key not in seen_findings:
                                seen_findings.add(key)
                                findings.append(
                                    DependencyFinding(
                                        kind="caller_impact",
                                        confidence=confidence,
                                        symbol=sym_name,
                                        source_file=call.file_path,
                                        source_line=call.line,
                                        target_file=sig.file_path,
                                        target_line=sig.start_line,
                                        summary=f"Cross-file caller of modified `{sym_name}`.",
                                    )
                                )

            # 2. Identify associated tests
            stem = PurePosixPath(changed_file).stem
            for tc in test_chunks:
                if tc.file_path == changed_file:
                    continue
                if (
                    any(sym in tc.calls for sym in (removed_defs | added_defs))
                    or any(mod in imp for imp in tc.imports for mod in changed_mods)
                    or (stem and stem in tc.file_path)
                ):
                    loc = f"{tc.file_path}:{tc.start_line}-{tc.end_line}"
                    if loc not in related_tests:
                        related_tests.append(loc)

        # Sort confirmed findings before heuristic ones
        findings.sort(
            key=lambda f: (
                0 if f.confidence == "confirmed" else 1,
                f.kind,
                f.source_file,
                f.source_line,
            )
        )
        return DependencyReport(findings=findings, related_tests=related_tests)

    @staticmethod
    def _is_shadowed_or_disjoint_import(
        file_imports: dict[str, set[str]],
        symbol_name: str,
        target_modules: set[str],
        local_defs: Optional[set[str]] = None,
    ) -> bool:
        """
        Returns True when `symbol_name` in the caller file is shadowed by a
        local definition or explicitly imported from a different module.
        """
        if local_defs and symbol_name in local_defs:
            return True
        imported_mods = file_imports.get(symbol_name, set())
        if imported_mods and not (imported_mods & target_modules):
            return True
        return False

    @staticmethod
    def _is_confirmed_import(
        file_imports: dict[str, set[str]],
        symbol_name: str,
        target_modules: set[str],
        local_defs: Optional[set[str]] = None,
    ) -> bool:
        if local_defs and symbol_name in local_defs:
            return False  # Shadowed by a local definition in the caller file
        imported_mods = file_imports.get(symbol_name, set())
        if not imported_mods:
            return False
        # Confirmed only if the symbol is imported exclusively from the target module(s)
        return bool(imported_mods & target_modules) and imported_mods <= target_modules

    @staticmethod
    def _parse_diff_definitions(diff_text: str) -> dict[str, dict[str, set[str]]]:
        changes: dict[str, dict[str, set[str]]] = {}
        current_file: Optional[str] = None

        for line in diff_text.splitlines():
            if line.startswith("diff --git "):
                parts = line.split(" ")
                if len(parts) >= 4:
                    current_file = parts[-1].removeprefix("b/").strip('"')
                    changes.setdefault(current_file, {"removed_defs": set(), "added_defs": set()})
            elif line.startswith("+++ "):
                path = line[4:].split("\t", 1)[0].strip('"').removeprefix("b/")
                if path and path != "/dev/null":
                    current_file = path
                    changes.setdefault(current_file, {"removed_defs": set(), "added_defs": set()})
            elif (
                current_file and line.startswith(("+", "-")) and not line.startswith(("+++", "---"))
            ):
                m = _DIFF_DEF_RE.match(line) or _DIFF_CLASS_RE.match(line)
                if m:
                    sign, sym = m.group(1), m.group(2)
                    bucket = "added_defs" if sign == "+" else "removed_defs"
                    changes[current_file][bucket].add(sym)

        return changes
