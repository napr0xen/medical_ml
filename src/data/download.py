"""Download source files with checksum verification and provenance tracking."""
from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path

import requests
import yaml

from src.config import ROOT, get_logger, get_settings

log = get_logger(__name__)
REGISTRY = ROOT / "configs" / "datasets.yaml"
SOURCE_DIRS = {"prism": "prism", "depmap": "depmap", "gdsc2": "gdsc"}
DEFAULT_SOURCES = ["prism", "depmap"]  # gdsc2 is optional (external validation): download_all(sources=["gdsc2"])


def load_registry(path: Path = REGISTRY) -> dict:
    return yaml.safe_load(Path(path).read_text())


def md5sum(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()  # noqa: S324 - integrity check against figshare's published md5, not security
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def download_file(url: str, dest: Path, expected_md5: str) -> dict:
    """Download to `dest` (skipped if already valid). Raises on checksum mismatch."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and md5sum(dest) == expected_md5:
        log.info("verified cached %s", dest.name)
    else:
        tmp = dest.with_suffix(dest.suffix + ".part")
        with requests.get(url, stream=True, timeout=60) as r:
            r.raise_for_status()
            with open(tmp, "wb") as f:
                for block in r.iter_content(1 << 20):
                    f.write(block)
        actual = md5sum(tmp)
        if actual != expected_md5:
            tmp.unlink()
            raise ValueError(f"checksum mismatch for {dest.name}: expected {expected_md5}, got {actual}")
        tmp.replace(dest)
        log.info("downloaded %s", dest.name)
    return {"file": dest.name, "url": url, "md5": expected_md5, "bytes": dest.stat().st_size,
            "download_date": date.fromtimestamp(dest.stat().st_mtime).isoformat()}


def download_all(raw_dir: Path | None = None, sources: list[str] | None = None) -> dict:
    """Download every registered file; returns provenance records per source."""
    raw_dir = raw_dir or get_settings().paths["data_raw"]
    reg = load_registry()
    out = {}
    for key in sources or DEFAULT_SOURCES:
        meta = reg[key]
        files = [download_file(f["url"], raw_dir / SOURCE_DIRS[key] / name, f["md5"]) for name, f in meta["files"].items()]
        out[key] = {k: meta[k] for k in ("name", "source", "repository", "version", "license", "citation")} | {"files": files}
    return out


def write_manifest(provenance: dict, extra: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"sources": provenance, **extra}, indent=2, default=str))
