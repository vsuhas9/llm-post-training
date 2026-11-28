"""Download and load the Spider text-to-SQL benchmark (Yu et al., 2018).

The question/SQL pairs on the Hugging Face hub (``xlangai/spider``) don't include the SQLite
databases, which execution accuracy needs. We download the official Yale release, re-hosted
on the hub with a pinned checksum, and verify it before use. Spider is CC BY-SA 4.0.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import zipfile
from dataclasses import dataclass
from pathlib import Path

import httpx

__all__ = ["SPIDER_URL", "SPIDER_SHA256", "default_spider_dir", "download_spider", "SpiderExample",
           "load_split", "db_path", "schema_ddl"]

SPIDER_URL = "https://huggingface.co/datasets/HAL-9001/spider-databases/resolve/main/spider_data.zip"
SPIDER_SHA256 = "00636695dabed6b5f4b8328a16b13e069a2f16591d5efcce57660669c85b121b"
_SPLIT_FILES = {"train": ["train_spider.json"], "train_all": ["train_spider.json", "train_others.json"],
                "dev": ["dev.json"]}


def default_spider_dir() -> Path:
    return Path(os.environ.get("SPIDER_DIR", Path.home() / ".cache" / "llm-post-training" / "spider"))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _find_root(base: Path) -> Path | None:
    for cand in [base, *base.glob("*"), *base.glob("*/*")]:
        if (cand / "dev.json").exists() and (cand / "database").is_dir():
            return cand
    return None


def download_spider(target: str | Path | None = None, url: str = SPIDER_URL,
                    sha256: str | None = SPIDER_SHA256) -> Path:
    """Download + verify + unzip Spider once. Returns the folder containing ``dev.json`` and ``database/``."""
    target = Path(target) if target else default_spider_dir()
    if (root := _find_root(target)) is not None:
        return root
    target.mkdir(parents=True, exist_ok=True)
    zip_path = target / "spider_data.zip"
    if not zip_path.exists():
        tmp = zip_path.with_suffix(".part")
        with httpx.stream("GET", url, follow_redirects=True, timeout=60) as r:
            r.raise_for_status()
            with open(tmp, "wb") as f:
                for chunk in r.iter_bytes(1 << 20):
                    f.write(chunk)
        tmp.rename(zip_path)
    if sha256 and (got := _sha256(zip_path)) != sha256:
        zip_path.unlink()
        raise RuntimeError(f"checksum mismatch for {url}: expected {sha256}, got {got}")
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(target)
    root = _find_root(target)
    if root is None:
        raise RuntimeError(f"couldn't find dev.json + database/ inside {zip_path}")
    return root


@dataclass
class SpiderExample:
    id: str
    db_id: str
    question: str
    gold_sql: str


def load_split(split: str = "dev", spider_dir: str | Path | None = None, limit: int | None = None) -> list[SpiderExample]:
    root = _find_root(Path(spider_dir)) if spider_dir else download_spider()
    if root is None:
        raise FileNotFoundError(f"no Spider data under {spider_dir}")
    out: list[SpiderExample] = []
    for fname in _SPLIT_FILES[split]:
        for i, ex in enumerate(json.loads((root / fname).read_text())):
            out.append(SpiderExample(id=f"{Path(fname).stem}-{i}", db_id=ex["db_id"],
                                     question=ex["question"], gold_sql=ex["query"]))
    return out[:limit] if limit else out


def db_path(db_id: str, spider_dir: str | Path) -> Path:
    root = _find_root(Path(spider_dir)) or Path(spider_dir)
    return root / "database" / db_id / f"{db_id}.sqlite"


def schema_ddl(sqlite_path: str | Path, sample_rows: int = 0) -> str:
    """The CREATE TABLE statements for a database, optionally with a few example rows per table.

    This is the usual way to show a model the schema in a text-to-SQL prompt.
    """
    conn = sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True)
    conn.text_factory = lambda b: b.decode("utf-8", errors="replace")
    try:
        tables = conn.execute(
            "SELECT name, sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL "
            "AND name NOT LIKE 'sqlite_%' ORDER BY name").fetchall()
        parts = []
        for name, ddl in tables:
            block = ddl.strip().rstrip(";") + ";"
            if sample_rows:
                try:
                    rows = conn.execute(f'SELECT * FROM "{name}" LIMIT {int(sample_rows)}').fetchall()
                except sqlite3.Error:
                    rows = []
                if rows:
                    block += "\n/* example rows:\n" + "\n".join(map(repr, rows)) + "\n*/"
            parts.append(block)
        return "\n\n".join(parts)
    finally:
        conn.close()
