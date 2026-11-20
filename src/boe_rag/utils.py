from __future__ import annotations

import hashlib
import json
import os
import re
import unicodedata
import uuid
from collections.abc import Iterable
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

SPACE_RE = re.compile(r"[ \t\u00a0]+")
BLANK_RE = re.compile(r"\n{3,}")
ARTICLE_RE = re.compile(
    r"\b(?:art(?:í|i)culo|art\.?|disposici(?:ó|o)n)\s+([\w.ªº-]+)", re.IGNORECASE
)


def local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1].lower() if "}" in tag else tag.lower()


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [SPACE_RE.sub(" ", line).strip() for line in text.splitlines()]
    return BLANK_RE.sub("\n\n", "\n".join(lines)).strip()


def normalized_key(text: str) -> str:
    value = unicodedata.normalize("NFKD", text.lower())
    value = "".join(char for char in value if not unicodedata.combining(char))
    return re.sub(r"[^a-z0-9]+", " ", value).strip()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def stable_uuid(namespace: str, value: str) -> str:
    return str(uuid.uuid5(uuid.uuid5(uuid.NAMESPACE_URL, namespace), value))


def atomic_write_bytes(path: Path, content: bytes) -> None:
    """Replace ``path`` atomically through a temporary file unique to this write.

    A fixed temporary name (``<path>.tmp``) is shared by every writer of the
    same path: two ingestion jobs indexing the same document at once
    (MAX_INGESTION_WORKERS > 1, a day job overlapping a range job) truncated and
    wrote the same temporary file, one could rename the other's half-written
    file into place, and the second rename failed with FileNotFoundError, so the
    document was reported as failed. The temporary file is removed on failure.

    The temporary file is created like ``open(path, "w")`` would create it
    (0o666 minus the umask), not with ``tempfile.mkstemp``: mkstemp always uses
    0o600, and after the rename every document, chunk file and cached response
    was readable only by its owner instead of following the umask as before.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(content)
        os.replace(temp, path)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise


def json_dump(path: Path, data: Any) -> None:
    text = json.dumps(data, ensure_ascii=False, indent=2, default=str)
    atomic_write_bytes(path, text.encode("utf-8"))


def jsonl_write(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
            count += 1
    return count


def parse_iso_date(value: str | None) -> date | None:
    """Parse BOE dates (AAAAMMDD), Spanish dates and ISO timestamps."""
    if not value:
        return None
    raw = value.strip()
    if not raw:
        return None
    if re.match(r"^\d{8}(?:T\d{6}Z?)?$", raw):
        try:
            return datetime.strptime(raw[:8], "%Y%m%d").date()
        except ValueError:
            return None
    if re.match(r"^\d{4}-\d{2}-\d{2}", raw):
        try:
            return date.fromisoformat(raw[:10])
        except ValueError:
            return None
    for fmt in ("%d/%m/%Y", "%d-%m-%Y"):
        try:
            return datetime.strptime(raw[:10], fmt).date()
        except ValueError:
            continue
    return None


def normalize_date(value: str | None) -> str | None:
    parsed = parse_iso_date(value)
    return parsed.isoformat() if parsed else (clean_text(value or "") or None)


def normalize_datetime(value: str | None) -> str | None:
    if not value:
        return None
    raw = value.strip()
    if re.fullmatch(r"(?:\d{8}|\d{4}-\d{2}-\d{2}|\d{2}/\d{2}/\d{4})", raw):
        return normalize_date(raw)
    if re.match(r"^\d{8}T\d{6}Z$", raw):
        try:
            return datetime.strptime(raw, "%Y%m%dT%H%M%SZ").replace(tzinfo=UTC).isoformat()
        except ValueError:
            pass
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        return parsed.isoformat()
    except ValueError:
        return normalize_date(raw)


def date_to_boe(value: date | str) -> str:
    if isinstance(value, date):
        return value.strftime("%Y%m%d")
    parsed = parse_iso_date(value)
    if not parsed:
        raise ValueError(f"Fecha no válida: {value}. Use AAAA-MM-DD o AAAAMMDD.")
    return parsed.strftime("%Y%m%d")


def extract_article_number(title: str, text: str = "") -> str | None:
    match = ARTICLE_RE.search(f"{title}\n{text[:300]}")
    return match.group(1).rstrip(".") if match else None


def batched(items: list[Any], size: int) -> Iterable[list[Any]]:
    for index in range(0, len(items), size):
        yield items[index : index + size]
