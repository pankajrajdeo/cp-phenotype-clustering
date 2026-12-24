"""Shared utility functions for the Cerebral Palsy sub-phenotyping pipeline.

Provides file I/O helpers (JSON, CSV, YAML) and directory management.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def write_json(data: Any, path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, default=str)


def read_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def safe_to_parquet(df: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    df.to_parquet(path, index=True)


def safe_to_csv(df: pd.DataFrame, path: str | Path, index: bool = False) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    df.to_csv(path, index=index)


def normalize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(col).strip().lower() for col in df.columns]
    return df


def make_feature_id(phecode: object, prefix: str = "phe_") -> str:
    value = str(phecode).strip()
    value = re.sub(r"\.0$", "", value)
    value = re.sub(r"[^A-Za-z0-9]+", "_", value).strip("_")
    return f"{prefix}{value}"


def clean_scalar(value: object) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()
