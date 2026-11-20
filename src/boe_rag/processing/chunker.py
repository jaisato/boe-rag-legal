from __future__ import annotations

from dataclasses import dataclass

from boe_rag.models import Chunk, LegalDocument, LegalSection
from boe_rag.utils import clean_text, stable_uuid


@dataclass(slots=True)
class LegalChunker:
    size_words: int = 420
    overlap_words: int = 70
    min_words: int = 35

    def __post_init__(self) -> None:
        if self.size_words <= 0:
            raise ValueError("size_words must be positive")
        if self.overlap_words < 0 or self.overlap_words >= self.size_words:
            raise ValueError("overlap_words must be >= 0 and smaller than size_words")
        if self.min_words < 1:
            raise ValueError("min_words must be positive")

    def _windows(self, text: str) -> list[str]:
        words = clean_text(text).split()
        if not words:
            return []
        if len(words) <= self.size_words:
            return [" ".join(words)]
        stride = self.size_words - self.overlap_words
        windows: list[str] = []
        for start in range(0, len(words), stride):
            end = min(len(words), start + self.size_words)
            window = words[start:end]
            if len(window) < self.min_words and windows:
                # The window starts `overlap_words` before the previous one ends:
                # append only the words the previous window does not have yet.
                # Appending the whole window repeated those words when
                # CHUNK_OVERLAP_WORDS < MIN_CHUNK_WORDS.
                previous_words = windows[-1].split()
                windows[-1] = " ".join(previous_words + window[self.overlap_words :])
                break
            windows.append(" ".join(window))
            if end >= len(words):
                break
        return windows

    def chunk_document(self, document: LegalDocument) -> list[Chunk]:
        chunks: list[Chunk] = []
        for section in document.sections:
            chunks.extend(self._chunk_section(document, section, len(chunks)))
        return chunks

    def _chunk_section(
        self, document: LegalDocument, section: LegalSection, start_index: int
    ) -> list[Chunk]:
        result: list[Chunk] = []
        for local_index, text in enumerate(self._windows(section.text)):
            chunk_index = start_index + local_index
            chunk_id = stable_uuid(
                "boe-rag-chunk",
                f"{document.id}:{section.id}:{local_index}:{text}",
            )
            metadata = {
                "section_kind": section.kind,
                "section_order": section.order,
                "local_chunk_index": local_index,
                "document_official": document.official,
                "eli_url": document.eli_url,
                **document.metadata,
                **section.metadata,
            }
            result.append(
                Chunk(
                    id=chunk_id,
                    document_id=document.id,
                    source=document.source,
                    title=document.title,
                    section_id=section.id,
                    section_title=section.title,
                    text=text,
                    chunk_index=chunk_index,
                    source_url=document.source_url,
                    publication_date=document.publication_date,
                    effective_date=section.effective_from or document.effective_date,
                    updated_at=document.updated_at,
                    article_number=section.article_number,
                    consolidated_informative=document.consolidated_informative,
                    metadata=metadata,
                )
            )
        return result
