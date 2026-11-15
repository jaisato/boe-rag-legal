from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from boe_rag.models import Chunk, LegalDocument
from boe_rag.utils import atomic_write_bytes, json_dump


class DocumentRepository:
    def __init__(self, processed_dir: Path) -> None:
        self.processed_dir = processed_dir
        self.documents_dir = processed_dir / "documents"
        self.chunks_dir = processed_dir / "chunks"
        self.documents_dir.mkdir(parents=True, exist_ok=True)
        self.chunks_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _safe_id(identifier: str) -> str:
        return "".join(char if char.isalnum() or char in "-_." else "_" for char in identifier)

    def document_path(self, document_id: str) -> Path:
        return self.documents_dir / f"{self._safe_id(document_id)}.json"

    def chunks_path(self, document_id: str) -> Path:
        return self.chunks_dir / f"{self._safe_id(document_id)}.jsonl"

    def save_document(self, document: LegalDocument) -> Path:
        path = self.document_path(document.id)
        json_dump(path, document.model_dump(mode="json"))
        return path

    def save_chunks(self, document_id: str, chunks: list[Chunk]) -> Path:
        path = self.chunks_path(document_id)
        payload = "".join(chunk.model_dump_json() + "\n" for chunk in chunks)
        atomic_write_bytes(path, payload.encode("utf-8"))
        return path

    def iter_documents(self) -> Iterator[LegalDocument]:
        for path in sorted(self.documents_dir.glob("*.json")):
            yield LegalDocument.model_validate_json(path.read_text(encoding="utf-8"))

    def iter_chunks(self) -> Iterator[Chunk]:
        for path in sorted(self.chunks_dir.glob("*.jsonl")):
            with path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        yield Chunk.model_validate_json(line)

    def load_chunks(self, document_id: str) -> list[Chunk]:
        path = self.chunks_path(document_id)
        if not path.exists():
            return []
        return [
            Chunk.model_validate_json(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def count(self) -> dict[str, int]:
        # /health/ready, /api/v1/stats and `boe-rag health` call this: count the
        # lines instead of validating every chunk with pydantic (the whole corpus
        # parsed on every probe, and one unreadable line made readiness fail).
        chunks = 0
        for path in self.chunks_dir.glob("*.jsonl"):
            with path.open("rb") as handle:
                chunks += sum(1 for line in handle if line.strip())
        return {
            "documents": sum(1 for _ in self.documents_dir.glob("*.json")),
            "chunks": chunks,
        }
