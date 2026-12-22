"""Versioned model artifacts: models/<name>/<version>/{model.joblib, metadata.json} + models/registry.json."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib

from src.config import get_settings


# SECURITY: joblib artifacts are pickle-based and can execute code on load. They are only created by this project's own
# training code into the git-ignored models/ folder. The SHA-256 stored in metadata.json detects ACCIDENTAL corruption or
# partial edits only; it is NOT protection against someone who can write to models/ (they can rewrite the hash too).
# Never load model files obtained from untrusted sources.
import re as _re

_SAFE = _re.compile(r"^[A-Za-z0-9_.-]+$")
def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def models_dir() -> Path:
    return get_settings().paths["models"]


def _registry_path(root: Path | None = None) -> Path:
    return (root or models_dir()) / "registry.json"


def read_registry(root: Path | None = None) -> dict:
    p = _registry_path(root)
    return json.loads(p.read_text()) if p.exists() else {"models": [], "best": None}


def new_version() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")


def save_model(artifact: dict, metadata: dict, root: Path | None = None) -> Path:
    """Persist artifact (featurizer + estimator + provenance) and its metadata; returns the version directory."""
    root = root or models_dir()
    name, version = metadata["model_name"], metadata.setdefault("version", new_version())
    d = root / name / version
    d.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, d / "model.joblib", compress=3)
    metadata["artifact_sha256"] = _sha256(d / "model.joblib")
    (d / "metadata.json").write_text(json.dumps(metadata, indent=2, default=str))
    reg = read_registry(root)
    reg["models"] = [m for m in reg["models"] if not (m["name"] == name and m["version"] == version)]
    reg["models"].append({"name": name, "version": version, "path": f"{name}/{version}", "created": metadata.get("training_date"),
                          "endpoint": metadata.get("target_endpoint"), "test_metrics": metadata.get("test_metrics", {}).get("pooled"),
                          "validation_strategy": metadata.get("validation_strategy")})
    _registry_path(root).write_text(json.dumps(reg, indent=2, default=str))
    return d


def set_best(name: str, version: str, root: Path | None = None) -> None:
    root = root or models_dir()
    reg = read_registry(root)
    if not any(m["name"] == name and m["version"] == version for m in reg["models"]):
        raise KeyError(f"{name}/{version} is not registered")
    reg["best"] = {"name": name, "version": version}
    _registry_path(root).write_text(json.dumps(reg, indent=2))


def load_model(name: str | None = None, version: str | None = None, root: Path | None = None) -> tuple[dict, dict]:
    """Returns (artifact, metadata). Defaults to the registry's best model."""
    root = root or models_dir()
    if name is None:
        best = read_registry(root)["best"]
        if not best:
            raise FileNotFoundError("no best model registered; run scripts/train_models.py")
        name, version = best["name"], best["version"]
    if version is None:
        versions = sorted(m["version"] for m in read_registry(root)["models"] if m["name"] == name)
        if not versions:
            raise FileNotFoundError(f"no versions of {name}")
        version = versions[-1]
    if not (_SAFE.match(name) and _SAFE.match(version)) or ".." in (name, version):
        raise ValueError(f"invalid model name/version: {name!r}/{version!r}")
    d = root / name / version
    if not (d / "model.joblib").exists():
        raise FileNotFoundError(f"missing artifact {d}")
    meta = json.loads((d / "metadata.json").read_text())
    if meta.get("artifact_sha256") != _sha256(d / "model.joblib"):
        raise ValueError(f"integrity check failed for {d / 'model.joblib'}")
    return joblib.load(d / "model.joblib"), meta
