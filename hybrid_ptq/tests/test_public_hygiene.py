"""Public repository hygiene: no machine-local paths, emails, secrets, or private cloud URIs."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

THIS_FILE = Path(__file__).resolve()
PKG_ROOT = THIS_FILE.parents[1]
REPO_ROOT = PKG_ROOT.parent

FORBIDDEN_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("unix_home_path", re.compile(r"/home/[a-zA-Z0-9._-]+(?:/|\b)")),
    ("windows_local_path", re.compile(r"[A-Za-z]:[/\\](?:Users|Projects|My Drive)[/\\]")),
    ("personal_email", re.compile(r"[A-Za-z0-9._%+-]+@gmail\.com", re.IGNORECASE)),
    ("noreply_email", re.compile(r"\d+\+[A-Za-z0-9._-]+@users\.noreply\.github\.com")),
    ("gcp_project_id", re.compile(r"gen-lang-client-\d+")),
    ("gcs_bucket_uri", re.compile(r"gs://[a-z0-9._-]+", re.IGNORECASE)),
    (
        "gdrive_folder_link",
        re.compile(r"drive\.google\.com/drive/folders/[A-Za-z0-9_-]{15,}", re.IGNORECASE),
    ),
    (
        "secret_token",
        re.compile(
            r"\b(?:ghp_[A-Za-z0-9]{10,}|github_pat_[A-Za-z0-9_]{10,}|hf_[A-Za-z0-9]{10,}|sk-[A-Za-z0-9_-]{16,})\b"
        ),
    ),
    ("private_key", re.compile(r"BEGIN [A-Z ]*PRIVATE KEY")),
]

SCAN_DIRS = (".github", "hybrid_ptq", "results", "docs", "recipes")
ROOT_EXACT_FILES = ("LICENSE", "THIRD_PARTY_LICENSES", ".gitignore")
ROOT_SUFFIXES = (".md", ".toml", ".cff", ".yml", ".yaml", ".txt")


class TestPublicHygiene(unittest.TestCase):
    def test_no_local_paths_or_personal_emails(self):
        offenders: list[tuple[str, str, str]] = []
        paths: list[Path] = []
        for dname in SCAN_DIRS:
            d = REPO_ROOT / dname
            if d.is_dir():
                paths.extend(p for p in d.rglob("*") if p.is_file())
        for p in REPO_ROOT.iterdir():
            if p.is_file() and (p.suffix in ROOT_SUFFIXES or p.name in ROOT_EXACT_FILES):
                paths.append(p)
        for p in paths:
            if p.resolve() == THIS_FILE:
                continue
            if "__pycache__" in p.parts or p.suffix in (".pyc", ".pyo"):
                continue
            try:
                text = p.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for label, pat in FORBIDDEN_PATTERNS:
                m = pat.search(text)
                if m:
                    offenders.append((str(p.relative_to(REPO_ROOT)), label, m.group(0)))
        self.assertEqual(offenders, [], f"forbidden patterns found: {offenders[:10]}")


if __name__ == "__main__":
    unittest.main()
