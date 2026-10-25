from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from boe_rag.models import Chunk
from boe_rag.repository import DocumentRepository
from boe_rag.reranker import token_set_ratio
from boe_rag.utils import clean_text, json_dump, jsonl_write, normalized_key, sha256_text

SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
GENERIC_TITLES = {"texto", "documento", "imagen ocr"}
SYSTEM_TEXT = (
    "Responde sólo con el contexto jurídico proporcionado, cita la fuente y no inventes "
    "contenido. Indica que el texto consolidado es informativo cuando corresponda."
)


@dataclass(slots=True)
class DatasetBuildResult:
    output_dir: Path
    documents: int
    chunks: int
    examples: int
    files: dict[str, int]


def _split_for_document(document_id: str) -> str:
    value = int(hashlib.sha256(document_id.encode("utf-8")).hexdigest()[:8], 16) % 100
    if value < 80:
        return "train"
    if value < 90:
        return "validation"
    return "test"


def _answer_from_chunk(chunk: Chunk, max_chars: int = 1200) -> str:
    sentences = SENTENCE_RE.split(clean_text(chunk.text))
    selected = " ".join(sentences[: min(4, len(sentences))])
    if len(selected) > max_chars:
        selected = selected[:max_chars].rsplit(" ", 1)[0] + "…"
    return selected


def _questions(chunk: Chunk) -> list[str]:
    title = clean_text(chunk.section_title).strip(" .:")
    document = clean_text(chunk.title).strip(" .:")
    questions: list[str] = []
    if chunk.article_number:
        questions.extend(
            [
                f"¿Qué establece el artículo {chunk.article_number} de {document}?",
                f"Resume el contenido del artículo {chunk.article_number} de {document}.",
            ]
        )
    elif normalized_key(title) not in GENERIC_TITLES and not title.lower().startswith("página"):
        questions.extend(
            [
                f"¿Qué dispone {title} de {document}?",
                f"Resume la sección «{title}» de {document}.",
            ]
        )
    else:
        questions.append(f"¿Cuál es el contenido relevante de este fragmento de {document}?")
    # Stable de-duplication.
    return list(dict.fromkeys(questions))


def _candidate_negatives(chunk: Chunk, chunks: list[Chunk], limit: int = 3) -> list[Chunk]:
    if limit <= 0:
        return []
    candidates = [
        item
        for item in chunks
        if item.id != chunk.id and item.document_id != chunk.document_id
    ]
    if len(candidates) < limit:
        candidates = [item for item in chunks if item.id != chunk.id]
    query_key = normalized_key(f"{chunk.section_title} {chunk.text[:500]}")
    ranked = sorted(
        candidates[:1500],
        key=lambda item: token_set_ratio(
            query_key, normalized_key(f"{item.section_title} {item.text[:500]}")
        ),
        reverse=True,
    )
    result: list[Chunk] = []
    seen_docs: set[str] = set()
    for item in ranked:
        if item.document_id in seen_docs and len(ranked) >= limit * 2:
            continue
        result.append(item)
        seen_docs.add(item.document_id)
        if len(result) >= limit:
            break
    return result


class DatasetBuilder:
    def __init__(self, repository: DocumentRepository) -> None:
        self.repository = repository

    def build(
        self,
        output_dir: Path,
        *,
        max_examples_per_chunk: int = 2,
        hard_negatives: int = 3,
    ) -> DatasetBuildResult:
        output_dir.mkdir(parents=True, exist_ok=True)
        chunks = list(self.repository.iter_chunks())
        documents = list(self.repository.iter_documents())
        if not chunks:
            raise ValueError("No processed chunks found. Run ingestion first.")

        corpus_rows = [
            {
                "id": chunk.id,
                "document_id": chunk.document_id,
                "title": chunk.title,
                "section_title": chunk.section_title,
                "text": chunk.embedding_text,
                "source_url": chunk.source_url,
                "metadata": {
                    "source": chunk.source,
                    "article_number": chunk.article_number,
                    "publication_date": chunk.publication_date,
                    "effective_date": chunk.effective_date,
                    "consolidated_informative": chunk.consolidated_informative,
                },
            }
            for chunk in chunks
        ]
        files: dict[str, int] = {"corpus.jsonl": jsonl_write(output_dir / "corpus.jsonl", corpus_rows)}

        retrieval: dict[str, list[dict[str, Any]]] = defaultdict(list)
        sft: dict[str, list[dict[str, Any]]] = defaultdict(list)
        evaluation: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for chunk in chunks:
            split = _split_for_document(chunk.document_id)
            negatives = _candidate_negatives(chunk, chunks, hard_negatives)
            answer = _answer_from_chunk(chunk)
            for number, question in enumerate(_questions(chunk)[:max_examples_per_chunk]):
                example_id = sha256_text(f"{chunk.id}:{number}:{question}")[:24]
                retrieval[split].append(
                    {
                        "id": example_id,
                        "query": question,
                        "anchor": question,
                        "positive": chunk.embedding_text,
                        "positive_chunk_id": chunk.id,
                        "positive_document_id": chunk.document_id,
                        "negative": negatives[0].embedding_text if negatives else "",
                        "negatives": [item.embedding_text for item in negatives],
                        "negative_chunk_ids": [item.id for item in negatives],
                    }
                )
                citation = (
                    f"[{chunk.document_id} — {chunk.section_title}]"
                    + (f" {chunk.source_url}" if chunk.source_url else "")
                )
                disclaimer = (
                    " El texto consolidado tiene carácter informativo."
                    if chunk.consolidated_informative
                    else ""
                )
                sft[split].append(
                    {
                        "id": example_id,
                        "messages": [
                            {"role": "system", "content": SYSTEM_TEXT},
                            {
                                "role": "user",
                                "content": f"Contexto:\n{chunk.text}\n\nPregunta: {question}",
                            },
                            {
                                "role": "assistant",
                                "content": f"{answer} {citation}.{disclaimer}".strip(),
                            },
                        ],
                        "source_chunk_id": chunk.id,
                        "source_document_id": chunk.document_id,
                    }
                )
                evaluation[split].append(
                    {
                        "id": example_id,
                        "query": question,
                        "relevant_chunk_ids": [chunk.id],
                        "relevant_document_ids": [chunk.document_id],
                        "reference_answer": answer,
                    }
                )

        for split in ("train", "validation", "test"):
            for prefix, rows in (
                ("retrieval", retrieval[split]),
                ("rag_sft", sft[split]),
                ("eval", evaluation[split]),
            ):
                filename = f"{prefix}_{split}.jsonl"
                files[filename] = jsonl_write(output_dir / filename, rows)

        source_counts = Counter(chunk.source for chunk in chunks)
        split_documents: dict[str, list[str]] = defaultdict(list)
        for document in documents:
            split_documents[_split_for_document(document.id)].append(document.id)
        manifest = {
            "format_version": "1.0",
            "created_at": datetime.now(UTC).isoformat(),
            "generator": "boe-rag-legal deterministic legal QA builder",
            "attribution": "Basado en datos de la Agencia Estatal Boletín Oficial del Estado",
            "legal_notice": (
                "Los textos consolidados tienen carácter informativo; verifique siempre el texto oficial."
            ),
            "documents": len(documents),
            "chunks": len(chunks),
            "examples": sum(len(rows) for rows in retrieval.values()),
            "sources": dict(source_counts),
            "split_documents": dict(split_documents),
            "files": files,
            "configuration": {
                "max_examples_per_chunk": max_examples_per_chunk,
                "hard_negatives": hard_negatives,
                "split_strategy": "SHA-256 by document: 80/10/10, preventing document leakage",
            },
        }
        json_dump(output_dir / "manifest.json", manifest)
        return DatasetBuildResult(
            output_dir=output_dir,
            documents=len(documents),
            chunks=len(chunks),
            examples=manifest["examples"],
            files=files,
        )


def validate_dataset(path: Path) -> dict[str, Any]:
    manifest_path = path / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    counts: dict[str, int] = {}
    split_docs: dict[str, set[str]] = defaultdict(set)
    for file_path in sorted(path.glob("*.jsonl")):
        count = 0
        with file_path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    errors.append(f"{file_path.name}:{line_number}: {exc}")
                    continue
                count += 1
                if file_path.name.startswith("retrieval_"):
                    split = file_path.stem.removeprefix("retrieval_")
                    doc_id = row.get("positive_document_id")
                    if doc_id:
                        split_docs[split].add(str(doc_id))
                    for key in ("query", "positive", "positive_chunk_id"):
                        if not row.get(key):
                            errors.append(f"{file_path.name}:{line_number}: missing {key}")
        counts[file_path.name] = count
    splits = list(split_docs)
    for index, first in enumerate(splits):
        for second in splits[index + 1 :]:
            overlap = split_docs[first] & split_docs[second]
            if overlap:
                errors.append(
                    f"Document leakage between {first} and {second}: {sorted(overlap)[:5]}"
                )
    return {
        "ok": not errors,
        "path": str(path),
        "counts": counts,
        "errors": errors,
        "manifest": manifest,
    }
