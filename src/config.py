"""Central configuration loader."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_FILE = ROOT / "configs" / "config.yaml"


@dataclass(frozen=True)
class Settings:
    name: str
    version: str
    seed: int
    endpoint: str
    primary_dataset: str
    disclaimer: str
    paths: dict[str, Path]


@lru_cache(maxsize=1)
def get_settings(config_file: Path = CONFIG_FILE) -> Settings:
    cfg = yaml.safe_load(Path(config_file).read_text())
    return Settings(
        name=cfg["project"]["name"],
        version=cfg["project"]["version"],
        seed=int(cfg["project"]["seed"]),
        endpoint=cfg["target"]["endpoint"],
        primary_dataset=cfg["target"]["primary_dataset"],
        disclaimer=" ".join(cfg["disclaimer"].split()),
        paths={k: ROOT / v for k, v in cfg["paths"].items()},
    )


def get_logger(name: str) -> logging.Logger:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    return logging.getLogger(name)
