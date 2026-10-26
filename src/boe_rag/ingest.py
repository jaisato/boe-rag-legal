from __future__ import annotations

import json
import logging
from collections.abc import Iterable
from datetime import date, timedelta
from pathlib import Path

from boe_rag.models import IngestionResult, LegalDocument
from boe_rag.parsers.boe_consolidated import parse_consolidated_document
from boe_rag.parsers.boe_daily import parse_sumario
from boe_rag.parsers.boe_original import parse_original_document
from boe_rag.parsers.catalog import catalog_total, parse_catalog_items
from boe_rag.processing.local_loader import LocalDocumentLoader
from boe_rag.runtime import Runtime
from boe_rag.sources.boe_client import BoeClient, BoeRequestError
from boe_rag.utils import batched, parse_iso_date, sha256_text

logger = logging.getLogger(__name__)
INDEX_FORMAT_VERSION = "1"


class IngestionService:
    def __init__(
        self,
        runtime: Runtime,
        *,
        boe_client: BoeClient | None = None,
        local_loader: LocalDocumentLoader | None = None,
    ) -> None:
        self.runtime = runtime
        self.settings = runtime.settings
        self._owns_boe_client = boe_client is None
        self.boe = boe_client or BoeClient(runtime.settings)
        self.local_loader = local_loader or LocalDocumentLoader(runtime.settings)

    def close(self) -> None:
        if self._owns_boe_client:
            self.boe.close()

    def __enter__(self) -> IngestionService:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _checksum(self, document: LegalDocument) -> str:
        payload = document.model_dump(mode="json", exclude={"fetched_at"})
        payload["_index_configuration"] = {
            "index_format_version": INDEX_FORMAT_VERSION,
            "vector_backend": self.settings.vector_backend,
            "collection_name": self.settings.collection_name,
            "embedding_provider": self.settings.embedding_provider,
            "embedding_model": self.settings.embedding_model,
            "embedding_dimension": self.settings.embedding_dimension,
            "chunk_size_words": self.settings.chunk_size_words,
            "chunk_overlap_words": self.settings.chunk_overlap_words,
        }
        return sha256_text(json.dumps(payload, ensure_ascii=False, sort_keys=True))

    def index_document(self, document: LegalDocument, *, force: bool = False) -> IngestionResult:
        checksum = self._checksum(document)
        if not force and self.runtime.state.is_current(document.id, checksum):
            return IngestionResult(
                document_id=document.id,
                status="skipped",
                message="El documento no ha cambiado desde la última indexación.",
            )
        try:
            chunks = self.runtime.chunker.chunk_document(document)
            if not chunks:
                raise ValueError("The document produced no chunks")
            self.runtime.ensure_schema()
            self.runtime.repository.save_document(document)
            self.runtime.repository.save_chunks(document.id, chunks)
            self.runtime.vector_store.delete_document(document.id)
            for batch in batched(chunks, self.settings.vector_batch_size):
                vectors = self.runtime.embedder.embed_documents(
                    [chunk.embedding_text for chunk in batch]
                )
                self.runtime.vector_store.upsert(batch, vectors)
            self.runtime.state.mark(
                document.id,
                document.source,
                checksum,
                "indexed",
                chunks=len(chunks),
                source_url=document.source_url,
                metadata={
                    "title": document.title,
                    "publication_date": document.publication_date,
                    "effective_date": document.effective_date,
                    "updated_at": document.updated_at,
                },
            )
            return IngestionResult(document_id=document.id, status="indexed", chunks=len(chunks))
        except Exception as exc:
            logger.exception("Failed to index %s", document.id)
            self.runtime.state.mark(
                document.id,
                document.source,
                checksum,
                "failed",
                source_url=document.source_url,
                error=str(exc),
            )
            return IngestionResult(
                document_id=document.id,
                status="failed",
                message=str(exc),
            )

    def ingest_ids(
        self,
        identifiers: Iterable[str],
        *,
        as_of: date | None = None,
        force: bool = False,
    ) -> list[IngestionResult]:
        results: list[IngestionResult] = []
        for identifier in identifiers:
            identifier = identifier.strip()
            if not identifier or identifier.startswith("#"):
                continue
            try:
                content = self.boe.get_consolidated_xml(identifier, force=force)
                document = parse_consolidated_document(
                    content,
                    as_of=as_of,
                    source_url=(
                        f"{self.settings.boe_base_url.rstrip('/')}/buscar/act.php?id={identifier}"
                    ),
                )
                results.append(self.index_document(document, force=force))
            except Exception as exc:
                logger.exception("Failed to ingest consolidated document %s", identifier)
                results.append(
                    IngestionResult(document_id=identifier, status="failed", message=str(exc))
                )
        return results

    def ingest_core(self, *, force: bool = False, as_of: date | None = None) -> list[IngestionResult]:
        path = self.settings.config_dir / "core_laws.txt"
        identifiers = [
            line.strip()
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
        return self.ingest_ids(identifiers, as_of=as_of, force=force)

    def ingest_day(
        self,
        value: str,
        *,
        sections: list[str] | None = None,
        force: bool = False,
        max_items: int | None = None,
    ) -> list[IngestionResult]:
        content = self.boe.get_sumario_xml(value, force=force)
        items = parse_sumario(content, self.settings.boe_base_url)
        section_filters = [item.casefold() for item in (sections or []) if item]
        if section_filters:
            items = [
                item
                for item in items
                if any(
                    needle in " ".join(
                        value or "" for value in (item.section, item.department, item.epigraph)
                    ).casefold()
                    for needle in section_filters
                )
            ]
        if max_items is not None:
            items = items[:max_items]
        results: list[IngestionResult] = []
        for item in items:
            if not item.xml_url:
                results.append(
                    IngestionResult(
                        document_id=item.document_id,
                        status="failed",
                        message="El sumario no contiene URL XML para este elemento.",
                    )
                )
                continue
            try:
                xml = self.boe.get_original_xml(item.xml_url, item.document_id, force=force)
                metadata = {**item.metadata, "daily_title": item.title}
                document = parse_original_document(
                    xml,
                    document_id=item.document_id,
                    source_url=item.html_url or item.xml_url,
                    publication_date=item.publication_date,
                    extra_metadata=metadata,
                )
                # The summary title is often more useful than an internal XML heading.
                if item.title and document.title == item.document_id:
                    document.title = item.title
                results.append(self.index_document(document, force=force))
            except Exception as exc:
                logger.exception("Failed to ingest daily item %s", item.document_id)
                results.append(
                    IngestionResult(
                        document_id=item.document_id, status="failed", message=str(exc)
                    )
                )
        return results

    def ingest_range(
        self,
        from_date: str,
        to_date: str,
        *,
        sections: list[str] | None = None,
        force: bool = False,
        max_items_per_day: int | None = None,
    ) -> list[IngestionResult]:
        start = parse_iso_date(from_date)
        end = parse_iso_date(to_date)
        if not start or not end or start > end:
            raise ValueError("Invalid date range")
        results: list[IngestionResult] = []
        current = start
        while current <= end:
            day = current.isoformat()
            try:
                results.extend(
                    self.ingest_day(
                        day,
                        sections=sections,
                        force=force,
                        max_items=max_items_per_day,
                    )
                )
            except Exception as exc:
                # One missing/failed sumario must not discard the days already
                # ingested: report it as a row and continue with the range.
                if isinstance(exc, BoeRequestError) and exc.status_code == 404:
                    results.append(
                        IngestionResult(
                            document_id=f"sumario-{day}",
                            status="skipped",
                            message="No hay sumario del BOE publicado para esta fecha.",
                        )
                    )
                else:
                    logger.exception("Failed to ingest BOE sumario for %s", day)
                    results.append(
                        IngestionResult(
                            document_id=f"sumario-{day}", status="failed", message=str(exc)
                        )
                    )
            current += timedelta(days=1)
        return results

    def catalog_ids(
        self,
        *,
        from_date: str | None = None,
        to_date: str | None = None,
        query: str | None = None,
        limit: int = 100,
        force: bool = False,
    ) -> list[str]:
        page_size = 50 if limit < 0 else max(1, min(100, limit))
        offset = 0
        identifiers: list[str] = []
        while limit < 0 or len(identifiers) < limit:
            remaining = page_size if limit < 0 else min(page_size, limit - len(identifiers))
            payload = self.boe.list_consolidated(
                from_date=from_date,
                to_date=to_date,
                query=query,
                offset=offset,
                limit=remaining,
                force=force,
            )
            items = parse_catalog_items(payload)
            page_ids = [str(item["identificador"]) for item in items]
            identifiers.extend(identifier for identifier in page_ids if identifier not in identifiers)
            total = catalog_total(payload)
            if not page_ids or len(page_ids) < remaining:
                break
            offset += len(page_ids)
            if total is not None and offset >= total:
                break
        return identifiers if limit < 0 else identifiers[:limit]

    def ingest_consolidated_catalog(
        self,
        *,
        from_date: str | None = None,
        to_date: str | None = None,
        query: str | None = None,
        limit: int = 100,
        as_of: date | None = None,
        force: bool = False,
    ) -> list[IngestionResult]:
        identifiers = self.catalog_ids(
            from_date=from_date,
            to_date=to_date,
            query=query,
            limit=limit,
            force=force,
        )
        return self.ingest_ids(identifiers, as_of=as_of, force=force)

    def ingest_local(
        self,
        path: Path,
        *,
        recursive: bool = True,
        force: bool = False,
        allowed_root: Path | None = None,
    ) -> list[IngestionResult]:
        results: list[IngestionResult] = []
        discovered = self.local_loader.discover(
            path, recursive=recursive, allowed_root=allowed_root
        )
        for file_path in discovered:
            try:
                # Re-validated against allowed_root right before opening (TOCTOU).
                document = self.local_loader.load(file_path, allowed_root=allowed_root)
                results.append(self.index_document(document, force=force))
            except Exception as exc:
                logger.exception("Failed to ingest local file %s", file_path)
                results.append(
                    IngestionResult(
                        document_id=f"LOCAL-{file_path.name}", status="failed", message=str(exc)
                    )
                )
        return results
