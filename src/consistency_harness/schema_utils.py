"""Draft 2020-12 JSON Schema loading and validation helpers with FormatChecker."""

from __future__ import annotations

import json
import os
import re
import tempfile
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker
from pydantic import BaseModel

SCHEMA_NAMES: tuple[str, ...] = (
    "product_bible",
    "shot_plan",
    "audit_report",
    "iteration_state",
)

_MODEL_TO_SCHEMA: dict[str, str] = {
    "ProductBible": "product_bible",
    "ShotPlan": "shot_plan",
    "AuditReport": "audit_report",
    "IterationState": "iteration_state",
}

_RFC3339_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}[Tt ]\d{2}:\d{2}:\d{2}(\.\d+)?([Zz]|[+-]\d{2}:\d{2})$"
)


class SchemaValidationError(ValueError):
    """Raised when a document fails Draft 2020-12 JSON Schema validation."""

    def __init__(self, schema_name: str, errors: list[str]) -> None:
        self.schema_name = schema_name
        self.errors = errors
        summary = "; ".join(errors[:5])
        if len(errors) > 5:
            summary += f" (+{len(errors) - 5} more)"
        super().__init__(f"Schema '{schema_name}' validation failed: {summary}")


def get_project_root() -> Path:
    """Locate repository root containing `schemas/`."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "schemas").is_dir():
            return parent
    return Path.cwd()


def get_schemas_dir(schemas_dir: Path | None = None) -> Path:
    """Return directory containing `*.schema.json` contracts."""
    if schemas_dir is not None:
        return Path(schemas_dir)
    return get_project_root() / "schemas"


def _build_format_checker() -> FormatChecker:
    checker = FormatChecker()

    @checker.checks("date-time", ValueError)
    def _check_datetime(value: object) -> bool:
        if not isinstance(value, str):
            return True
        if not _RFC3339_RE.match(value):
            raise ValueError(f"Not a valid RFC 3339 date-time string: {value!r}")
        normalized = value.replace("Z", "+00:00").replace("z", "+00:00")
        datetime.fromisoformat(normalized)
        return True

    return checker


@lru_cache(maxsize=16)
def load_schema(name: str, schemas_dir: Path | None = None) -> dict[str, Any]:
    """Load one of the 4 JSON Schemas by logical name."""
    normalized = name.removesuffix(".schema.json").removesuffix(".json")
    if normalized not in SCHEMA_NAMES:
        raise ValueError(f"Unknown schema name {name!r}; expected one of {SCHEMA_NAMES}")
    path = get_schemas_dir(schemas_dir) / f"{normalized}.schema.json"
    if not path.is_file():
        raise FileNotFoundError(f"Schema file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        schema = json.load(fh)
    Draft202012Validator.check_schema(schema)
    return schema


@lru_cache(maxsize=16)
def get_validator(name: str, schemas_dir: Path | None = None) -> Draft202012Validator:
    """Return a cached Draft 2020-12 validator with strict FormatChecker."""
    schema = load_schema(name, schemas_dir=schemas_dir)
    return Draft202012Validator(schema, format_checker=_build_format_checker())


def validate_instance(
    name: str,
    data: dict[str, Any],
    schemas_dir: Path | None = None,
) -> None:
    """Validate a raw JSON-compatible dict against `schemas/<name>.schema.json`."""
    validator = get_validator(name, schemas_dir=schemas_dir)
    errors = sorted(validator.iter_errors(data), key=lambda err: list(err.absolute_path))
    if errors:
        formatted = []
        for err in errors:
            path = ".".join(str(p) for p in err.absolute_path) or "<root>"
            formatted.append(f"{path}: {err.message}")
        raise SchemaValidationError(name, formatted)


def infer_schema_name(model: BaseModel) -> str:
    """Infer logical schema name from a top-level Pydantic model instance."""
    cls_name = type(model).__name__
    if cls_name not in _MODEL_TO_SCHEMA:
        raise ValueError(
            f"Cannot infer schema for model {cls_name!r}; pass schema_name explicitly"
        )
    return _MODEL_TO_SCHEMA[cls_name]


def validate_model(
    model: BaseModel,
    schema_name: str | None = None,
    schemas_dir: Path | None = None,
) -> dict[str, Any]:
    """Serialize a Pydantic model to JSON mode, validate against JSON Schema, and return payload."""
    name = schema_name or infer_schema_name(model)
    payload = model.model_dump(mode="json")
    validate_instance(name, payload, schemas_dir=schemas_dir)
    return payload


def validate_json_file(
    name: str,
    path: Path | str,
    schemas_dir: Path | None = None,
) -> dict[str, Any]:
    """Load a JSON file from disk and validate it against `schemas/<name>.schema.json`."""
    file_path = Path(path)
    with file_path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    validate_instance(name, data, schemas_dir=schemas_dir)
    return data


def dump_validated_json(
    model: BaseModel,
    path: Path | str,
    schema_name: str | None = None,
    schemas_dir: Path | None = None,
) -> Path:
    """Validate a Pydantic model against its JSON Schema and atomically write JSON to disk."""
    payload = validate_model(model, schema_name=schema_name, schemas_dir=schemas_dir)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(serialized)
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return target


__all__ = [
    "SCHEMA_NAMES",
    "SchemaValidationError",
    "get_project_root",
    "get_schemas_dir",
    "load_schema",
    "get_validator",
    "validate_instance",
    "infer_schema_name",
    "validate_model",
    "validate_json_file",
    "dump_validated_json",
]
