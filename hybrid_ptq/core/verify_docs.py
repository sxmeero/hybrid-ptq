"""Zero-GPU documentation, code-snippet, version, and release-manifest verifier."""

from __future__ import annotations

import argparse
import ast
import json
import re
from pathlib import Path
from typing import Any

from .atomic_io import atomic_write_text

_FENCED_PY_RE = re.compile(
    r"^(?P<fence>`{3,})[ \t]*(?P<lang>python|py)[ \t]*\r?\n(?P<code>.*?)^(?P=fence)[ \t]*$",
    re.MULTILINE | re.DOTALL | re.IGNORECASE,
)
_NEGATIVE_EXAMPLE_RE = re.compile(
    r"^\s*#\s*(?:BAD|WRONG|ANTI-PATTERN|DO\s+NOT\s+USE|UNSAFE)\b",
    re.MULTILINE | re.IGNORECASE,
)
_SHELL_PREFIX_RE = re.compile(r"^\s*(?:\$|>>>)\s+")
_DEFAULT_LOWER_FLOOR_RE = re.compile(r">=\s*v?1\.[0-6]\b", re.IGNORECASE)


def extract_fenced_python_blocks(markdown_text: str, *, source_name: str) -> list[dict[str, Any]]:
    """Extract fenced ``python`` / ``py`` code blocks with 1-indexed starting line numbers."""
    blocks: list[dict[str, Any]] = []
    for match in _FENCED_PY_RE.finditer(markdown_text):
        start_line = markdown_text[: match.start()].count("\n") + 1
        code = match.group("code")
        blocks.append(
            {
                "source": source_name,
                "line": start_line,
                "code_line": start_line + 1,
                "lang": match.group("lang").lower(),
                "code": code,
            }
        )
    return blocks


def _is_negative_example(source_name: str, code: str) -> bool:
    norm = source_name.replace("\\", "/")
    if norm == "docs/DEAD_ENDS.md" or norm.endswith("/DEAD_ENDS.md"):
        return True
    return _NEGATIVE_EXAMPLE_RE.search(code) is not None


def _is_torch_load_call(node: ast.Call) -> bool:
    func = node.func
    if isinstance(func, ast.Attribute) and func.attr == "load":
        return isinstance(func.value, ast.Name) and func.value.id == "torch"
    return False


def _is_model_load_call(node: ast.Call) -> bool:
    func = node.func
    return (
        isinstance(func, ast.Attribute)
        and func.attr == "load"
        and isinstance(func.value, ast.Name)
        and func.value.id == "model"
    )


def _is_cache_ctor_call(node: ast.Call) -> bool:
    func = node.func
    return isinstance(func, ast.Name) and func.id == "Cache"


def _strip_shell_only_lines(code: str) -> str:
    """Only strip leading shell prompt lines if the whole block is not already valid Python."""
    lines = code.splitlines(keepends=True)
    kept: list[str] = []
    for line in lines:
        if _SHELL_PREFIX_RE.match(line):
            kept.append(f"# {line}")
        else:
            kept.append(line)
    return "".join(kept)


def check_python_code_blocks(repo_root: Path) -> dict[str, Any]:
    """Validate syntax and safety invariants of fenced Python blocks in README and docs/*.md."""
    root = Path(repo_root)
    md_files: list[Path] = []
    readme = root / "README.md"
    if readme.is_file():
        md_files.append(readme)
    docs_dir = root / "docs"
    if docs_dir.is_dir():
        md_files.extend(sorted(docs_dir.glob("*.md")))

    syntax_errors: list[dict[str, Any]] = []
    unsafe_patterns: list[dict[str, Any]] = []
    blocks_checked = 0
    blocks_skipped_negative = 0

    for md_path in md_files:
        rel_name = str(md_path.relative_to(root)).replace("\\", "/")
        try:
            text = md_path.read_text(encoding="utf-8")
        except OSError as exc:
            syntax_errors.append({"source": rel_name, "line": 1, "error": f"read error: {exc}"})
            continue
        for block in extract_fenced_python_blocks(text, source_name=rel_name):
            blocks_checked += 1
            code = block["code"]
            code_line = int(block["code_line"])
            try:
                tree = ast.parse(code, filename=f"{rel_name}:{code_line}")
            except SyntaxError as exc:
                stripped = _strip_shell_only_lines(code)
                if stripped != code:
                    try:
                        tree = ast.parse(stripped, filename=f"{rel_name}:{code_line}")
                    except SyntaxError:
                        tree = None
                else:
                    tree = None
                if tree is None:
                    abs_line = code_line + (exc.lineno or 1) - 1
                    syntax_errors.append(
                        {
                            "source": rel_name,
                            "line": abs_line,
                            "error": exc.msg or str(exc),
                        }
                    )
                    continue

            if _is_negative_example(rel_name, code):
                blocks_skipped_negative += 1
                continue

            earliest_model_load: tuple[int, int] | None = None
            earliest_cache_ctor: tuple[int, int] | None = None

            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                pos = (getattr(node, "lineno", 0), getattr(node, "col_offset", 0))
                if _is_torch_load_call(node):
                    for kw in node.keywords:
                        if (
                            kw.arg == "weights_only"
                            and isinstance(kw.value, ast.Constant)
                            and kw.value.value is False
                        ):
                            unsafe_patterns.append(
                                {
                                    "source": rel_name,
                                    "line": code_line + pos[0] - 1,
                                    "rule": "no_weights_only_false",
                                    "detail": "torch.load(..., weights_only set to False) violates loader safety policy",
                                }
                            )
                if _is_model_load_call(node):
                    if earliest_model_load is None or pos < earliest_model_load:
                        earliest_model_load = pos
                if _is_cache_ctor_call(node):
                    if earliest_cache_ctor is None or pos < earliest_cache_ctor:
                        earliest_cache_ctor = pos

            if (
                earliest_model_load is not None
                and earliest_cache_ctor is not None
                and earliest_model_load < earliest_cache_ctor
            ):
                unsafe_patterns.append(
                    {
                        "source": rel_name,
                        "line": code_line + earliest_model_load[0] - 1,
                        "rule": "cache_before_model_load",
                        "detail": "model.load(...) is called before Cache(...) in the same snippet",
                    }
                )

    passed = not syntax_errors and not unsafe_patterns
    return {
        "pass": passed,
        "files_scanned": len(md_files),
        "blocks_checked": blocks_checked,
        "blocks_skipped_negative": blocks_skipped_negative,
        "syntax_errors": syntax_errors,
        "unsafe_patterns": unsafe_patterns,
    }


def _read_optional_text(path: Path) -> tuple[str | None, str | None]:
    try:
        return path.read_text(encoding="utf-8"), None
    except OSError as exc:
        return None, str(exc)


def check_version_sync(repo_root: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    """Verify 5-way version sync across manifest, __init__.py, pyproject.toml, CITATION.cff, README.md."""
    root = Path(repo_root)
    versions: dict[str, str | None] = {
        "results/release_manifest.json": (
            str(manifest["version"]) if manifest.get("version") is not None else None
        )
    }
    errors: list[str] = []

    specs = (
        ("hybrid_ptq/__init__.py", r'^__version__\s*=\s*"([^"]+)"', re.MULTILINE),
        ("pyproject.toml", r'^version\s*=\s*"([^"]+)"', re.MULTILINE),
        ("CITATION.cff", r'^version:\s*"([^"]+)"', re.MULTILINE),
        ("README.md", r"version\s*=\s*\{([^}]+)\}", 0),
    )
    for rel, pattern, flags in specs:
        txt, err = _read_optional_text(root / rel)
        if err is not None or txt is None:
            versions[rel] = None
            errors.append(f"failed to read {rel}: {err}")
            continue
        match = re.search(pattern, txt, flags)
        if match is None:
            versions[rel] = None
            errors.append(f"version pattern not found in {rel}")
        else:
            versions[rel] = match.group(1).strip()

    expected = versions.get("results/release_manifest.json")
    mismatches = {
        rel: ver
        for rel, ver in versions.items()
        if expected is None or ver is None or ver != expected
    }
    passed = expected is not None and not errors and not mismatches
    return {
        "pass": passed,
        "expected": expected,
        "versions": versions,
        "mismatches": mismatches,
        "errors": errors,
    }


def check_manifest_doc_sync(repo_root: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    """Verify security floor, recurrent_dtype guidance, and key verified metrics match docs."""
    root = Path(repo_root)
    rules = manifest.get("doc_sync_rules", {}) if isinstance(manifest, dict) else {}

    floor = str(manifest.get("exllamav3_security_floor", "")).strip()
    recurrent_dtype = str(manifest.get("recurrent_dtype", "")).strip()

    security_files = list(
        rules.get(
            "security_floor_files", ["README.md", "SECURITY.md", "docs/RUNNING_CHECKPOINTS.md"]
        )
    )
    recurrent_files = list(
        rules.get("recurrent_dtype_files", ["README.md", "docs/RUNNING_CHECKPOINTS.md"])
    )
    lower_floor_pat = str(rules.get("forbidden_lower_floor_pattern", r">=\s*v?1\.[0-6]\b"))
    try:
        lower_floor_re = re.compile(lower_floor_pat, re.IGNORECASE)
    except re.error:
        lower_floor_re = _DEFAULT_LOWER_FLOOR_RE

    missing_floor: list[str] = []
    stale_lower_floors: list[dict[str, str]] = []
    missing_recurrent_dtype: list[str] = []
    missing_tokens: list[dict[str, str]] = []
    read_errors: list[str] = []

    text_cache: dict[str, str] = {}

    def _get_text(rel: str) -> str | None:
        if rel in text_cache:
            return text_cache[rel]
        txt, err = _read_optional_text(root / rel)
        if err is not None or txt is None:
            read_errors.append(f"failed to read {rel}: {err}")
            return None
        text_cache[rel] = txt
        return txt

    for rel in security_files:
        txt = _get_text(rel)
        if txt is None:
            continue
        if not floor or floor not in txt:
            missing_floor.append(rel)
        match = lower_floor_re.search(txt)
        if match is not None:
            stale_lower_floors.append({"file": rel, "match": match.group(0)})

    for rel in recurrent_files:
        txt = _get_text(rel)
        if txt is None:
            continue
        if not recurrent_dtype or f"recurrent_dtype={recurrent_dtype}" not in txt:
            missing_recurrent_dtype.append(rel)

    required_tokens = rules.get("required_doc_tokens", {})
    if isinstance(required_tokens, dict):
        for rel, tokens in required_tokens.items():
            txt = _get_text(rel)
            if txt is None:
                continue
            for tok in tokens:
                tok_s = str(tok)
                if tok_s not in txt:
                    missing_tokens.append({"file": rel, "token": tok_s})

    passed = (
        bool(floor)
        and bool(recurrent_dtype)
        and not read_errors
        and not missing_floor
        and not stale_lower_floors
        and not missing_recurrent_dtype
        and not missing_tokens
    )
    return {
        "pass": passed,
        "security_floor": floor,
        "recurrent_dtype": recurrent_dtype,
        "missing_floor": missing_floor,
        "stale_lower_floors": stale_lower_floors,
        "missing_recurrent_dtype": missing_recurrent_dtype,
        "missing_tokens": missing_tokens,
        "read_errors": read_errors,
    }


def load_release_manifest(manifest_path: Path) -> dict[str, Any]:
    """Load and lightly validate the JSON release manifest."""
    raw = manifest_path.read_text(encoding="utf-8")
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError(f"release manifest must be a JSON object: {manifest_path}")
    return data


def verify_docs(
    repo_root: str | Path = ".", manifest_path: str | Path | None = None
) -> dict[str, Any]:
    """Run all zero-GPU documentation verification checks and return a structured report."""
    root = Path(repo_root).resolve()
    mpath = (
        Path(manifest_path).resolve()
        if manifest_path is not None
        else (root / "results" / "release_manifest.json")
    )

    manifest_error: str | None = None
    manifest: dict[str, Any] = {}
    try:
        manifest = load_release_manifest(mpath)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        manifest_error = str(exc)

    py_report = check_python_code_blocks(root)
    if manifest_error is not None:
        version_report: dict[str, Any] = {"pass": False, "errors": [manifest_error]}
        doc_sync_report: dict[str, Any] = {"pass": False, "read_errors": [manifest_error]}
    else:
        version_report = check_version_sync(root, manifest)
        doc_sync_report = check_manifest_doc_sync(root, manifest)

    checks = {
        "manifest_loaded": manifest_error is None,
        "python_code_blocks": bool(py_report["pass"]),
        "version_sync": bool(version_report["pass"]),
        "manifest_doc_sync": bool(doc_sync_report["pass"]),
    }
    return {
        "pass": all(checks.values()),
        "checks": checks,
        "details": {
            "repo_root": str(root),
            "manifest_path": str(mpath),
            "manifest_error": manifest_error,
            "python_code_blocks": py_report,
            "version_sync": version_report,
            "manifest_doc_sync": doc_sync_report,
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Verify docs Python snippets, 5-way version sync, and release manifest consistency."
    )
    ap.add_argument("--repo-root", default=".", help="repository root directory (default: .)")
    ap.add_argument(
        "--manifest",
        default=None,
        help="path to release_manifest.json (default: <repo-root>/results/release_manifest.json)",
    )
    ap.add_argument(
        "--out", default=None, help="optional path to write full JSON report atomically"
    )
    ap.add_argument("--quiet", action="store_true", help="suppress stdout JSON summary")
    args = ap.parse_args(argv)

    report = verify_docs(repo_root=args.repo_root, manifest_path=args.manifest)
    if args.out:
        atomic_write_text(args.out, json.dumps(report, indent=2) + "\n")
    if not args.quiet:
        summary = {
            "pass": report["pass"],
            "checks": report["checks"],
            "blocks_checked": report["details"]["python_code_blocks"]["blocks_checked"],
            "syntax_errors": report["details"]["python_code_blocks"]["syntax_errors"],
            "unsafe_patterns": report["details"]["python_code_blocks"]["unsafe_patterns"],
            "version_mismatches": report["details"]["version_sync"].get("mismatches", {}),
            "missing_floor": report["details"]["manifest_doc_sync"].get("missing_floor", []),
            "stale_lower_floors": report["details"]["manifest_doc_sync"].get(
                "stale_lower_floors", []
            ),
            "missing_recurrent_dtype": report["details"]["manifest_doc_sync"].get(
                "missing_recurrent_dtype", []
            ),
            "missing_tokens": report["details"]["manifest_doc_sync"].get("missing_tokens", []),
        }
        print(json.dumps(summary, indent=2))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
