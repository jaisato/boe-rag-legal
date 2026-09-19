from __future__ import annotations

from collections.abc import Iterator
from typing import Any


def _walk(value: Any) -> Iterator[dict[str, Any]]:
    if isinstance(value, dict):
        if "identificador" in value and str(value.get("identificador", "")).startswith("BOE-"):
            yield value
        for child in value.values():
            yield from _walk(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk(child)


def parse_catalog_items(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract catalog rows without depending on one response envelope version."""
    seen: set[str] = set()
    result: list[dict[str, Any]] = []
    for item in _walk(payload):
        identifier = str(item["identificador"])
        if identifier not in seen:
            seen.add(identifier)
            result.append(item)
    return result


def catalog_total(payload: dict[str, Any]) -> int | None:
    for key in ("total", "total_registros", "totalRecords", "count"):
        value = payload.get(key)
        if isinstance(value, int):
            return value
        if isinstance(value, str) and value.isdigit():
            return int(value)
    data = payload.get("data")
    if isinstance(data, dict):
        return catalog_total(data)
    return None
