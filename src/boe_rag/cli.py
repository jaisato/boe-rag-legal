from __future__ import annotations

import json
from dataclasses import asdict
from datetime import date
from pathlib import Path
from typing import Any

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from boe_rag.config import get_settings
from boe_rag.dataset import DatasetBuilder, validate_dataset
from boe_rag.evaluation import evaluate_retrieval
from boe_rag.ingest import IngestionService
from boe_rag.logging import configure_logging
from boe_rag.models import IngestionResult, SearchFilters
from boe_rag.rag import RAGService
from boe_rag.runtime import get_runtime
from boe_rag.training import train_generator, train_retriever
from boe_rag.utils import parse_iso_date

app = typer.Typer(
    name="boe-rag",
    help="Ingesta, datasets, entrenamiento y consulta del RAG jurídico BOE.",
    no_args_is_help=True,
)
console = Console()


@app.callback()
def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level, json_logs=False)


def _print_json(payload: Any) -> None:
    if hasattr(payload, "model_dump"):
        payload = payload.model_dump(mode="json")
    console.print_json(json.dumps(payload, ensure_ascii=False, default=str))


def _print_ingestion(results: list[IngestionResult]) -> None:
    table = Table(title="Resultado de ingesta")
    table.add_column("Documento")
    table.add_column("Estado")
    table.add_column("Chunks", justify="right")
    table.add_column("Detalle")
    for result in results:
        style = "green" if result.status == "indexed" else "yellow" if result.status == "skipped" else "red"
        # Identificadores y mensajes de error son texto ajeno: sin escape, rich
        # interpreta "[algo]" como marcado (lo borra) y "[/algo]" aborta la salida.
        table.add_row(
            escape(result.document_id),
            f"[{style}]{result.status}[/{style}]",
            str(result.chunks),
            escape(result.message),
        )
    console.print(table)
    failed = sum(result.status == "failed" for result in results)
    console.print(f"Indexados: {sum(r.status == 'indexed' for r in results)} | Omitidos: {sum(r.status == 'skipped' for r in results)} | Fallidos: {failed}")
    if failed:
        raise typer.Exit(code=2)


def _as_of(value: str | None) -> date | None:
    if not value:
        return None
    parsed = parse_iso_date(value)
    if not parsed:
        raise typer.BadParameter("Use una fecha AAAA-MM-DD")
    return parsed


@app.command("ingest-core")
def ingest_core(
    force: bool = typer.Option(False, "--force", help="Reindexar aunque no haya cambios."),
    as_of: str | None = typer.Option(None, "--as-of", help="Versión vigente a AAAA-MM-DD."),
) -> None:
    results = IngestionService(get_runtime()).ingest_core(force=force, as_of=_as_of(as_of))
    _print_ingestion(results)


@app.command("ingest-day")
def ingest_day(
    day: str = typer.Argument(..., help="Fecha AAAA-MM-DD o AAAAMMDD."),
    section: list[str] | None = typer.Option(None, "--section", "-s"),
    max_items: int | None = typer.Option(None, "--max-items"),
    force: bool = typer.Option(False, "--force"),
) -> None:
    results = IngestionService(get_runtime()).ingest_day(
        day, sections=section or [], max_items=max_items, force=force
    )
    _print_ingestion(results)


@app.command("ingest-range")
def ingest_range(
    from_date: str = typer.Argument(..., help="Fecha inicial."),
    to_date: str = typer.Argument(..., help="Fecha final inclusiva."),
    section: list[str] | None = typer.Option(None, "--section", "-s"),
    max_items_per_day: int | None = typer.Option(None, "--max-items-per-day"),
    force: bool = typer.Option(False, "--force"),
) -> None:
    results = IngestionService(get_runtime()).ingest_range(
        from_date,
        to_date,
        sections=section or [],
        max_items_per_day=max_items_per_day,
        force=force,
    )
    _print_ingestion(results)


@app.command("ingest-ids")
def ingest_ids(
    identifiers: list[str] = typer.Argument(..., help="Uno o varios identificadores BOE-A-..."),
    as_of: str | None = typer.Option(None, "--as-of"),
    force: bool = typer.Option(False, "--force"),
) -> None:
    results = IngestionService(get_runtime()).ingest_ids(
        identifiers, as_of=_as_of(as_of), force=force
    )
    _print_ingestion(results)


@app.command("ingest-consolidated")
def ingest_consolidated(
    from_date: str | None = typer.Option(None, "--from"),
    to_date: str | None = typer.Option(None, "--to"),
    query: str | None = typer.Option(None, "--query"),
    limit: int = typer.Option(100, "--limit", help="-1 para todos los resultados."),
    as_of: str | None = typer.Option(None, "--as-of"),
    force: bool = typer.Option(False, "--force"),
) -> None:
    results = IngestionService(get_runtime()).ingest_consolidated_catalog(
        from_date=from_date,
        to_date=to_date,
        query=query,
        limit=limit,
        as_of=_as_of(as_of),
        force=force,
    )
    _print_ingestion(results)


@app.command("ingest-local")
def ingest_local(
    path: Path = typer.Argument(..., exists=True, readable=True),
    recursive: bool = typer.Option(True, "--recursive/--no-recursive"),
    force: bool = typer.Option(False, "--force"),
) -> None:
    results = IngestionService(get_runtime()).ingest_local(
        path, recursive=recursive, force=force
    )
    _print_ingestion(results)


@app.command("search")
def search(
    query: str = typer.Argument(...),
    top_k: int = typer.Option(8, "--top-k", min=1, max=50),
    source: str | None = typer.Option(None, "--source"),
    document_id: list[str] | None = typer.Option(None, "--document-id"),
) -> None:
    filters = SearchFilters(source=source, document_ids=document_id or [])
    hits = RAGService(get_runtime()).search(query, top_k=top_k, filters=filters)
    _print_json([hit.model_dump(mode="json") for hit in hits])


@app.command("ask")
def ask(
    query: str = typer.Argument(...),
    top_k: int = typer.Option(8, "--top-k", min=1, max=30),
    source: str | None = typer.Option(None, "--source"),
) -> None:
    answer = RAGService(get_runtime()).answer(
        query, top_k=top_k, filters=SearchFilters(source=source)
    )
    # La pregunta, la respuesta (del LLM o extractos literales) y los datos de las
    # fuentes se muestran literales: rich trataba "[sic]" o "[texto](url)" como
    # marcado y los quitaba de la respuesta, y un "[/...]" abortaba con MarkupError.
    console.rule(escape(answer.query))
    console.print(answer.answer, markup=False)
    console.rule("Fuentes")
    for citation in answer.citations:
        console.print(
            f"[{citation.number}] [bold]{escape(citation.title)}[/bold] — "
            f"{escape(citation.section_title)}\n"
            f"    {escape(citation.source_url or citation.document_id)} "
            f"(score={citation.score:.3f})"
        )
    console.print(f"\n[yellow]{escape(answer.warning)}[/yellow]")


@app.command("dataset-build")
def dataset_build(
    output: Path | None = typer.Option(None, "--output", "-o"),
    examples_per_chunk: int = typer.Option(2, "--examples-per-chunk", min=1, max=5),
    hard_negatives: int = typer.Option(3, "--hard-negatives", min=0, max=20),
) -> None:
    runtime = get_runtime()
    destination = output or runtime.settings.dataset_dir / "boe_legal"
    result = DatasetBuilder(runtime.repository).build(
        destination,
        max_examples_per_chunk=examples_per_chunk,
        hard_negatives=hard_negatives,
    )
    _print_json(asdict(result))


@app.command("dataset-validate")
def dataset_validate(path: Path = typer.Argument(..., exists=True, file_okay=False)) -> None:
    result = validate_dataset(path)
    _print_json(result)
    if not result["ok"]:
        raise typer.Exit(code=2)


@app.command("train-retriever")
def train_retriever_command(
    dataset_dir: Path = typer.Argument(..., exists=True, file_okay=False),
    output_dir: Path = typer.Option(Path("data/models/retriever"), "--output"),
    base_model: str = typer.Option("BAAI/bge-m3", "--base-model"),
    epochs: float = typer.Option(1.0, "--epochs", min=0.1),
    batch_size: int = typer.Option(8, "--batch-size", min=1),
    learning_rate: float = typer.Option(2e-5, "--learning-rate"),
    fp16: bool = typer.Option(False, "--fp16"),
    bf16: bool = typer.Option(False, "--bf16"),
) -> None:
    result = train_retriever(
        dataset_dir,
        output_dir,
        base_model=base_model,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        fp16=fp16,
        bf16=bf16,
    )
    _print_json(result)


@app.command("train-generator")
def train_generator_command(
    dataset_dir: Path = typer.Argument(..., exists=True, file_okay=False),
    base_model: str = typer.Option(..., "--base-model", help="Modelo causal compatible con Transformers."),
    output_dir: Path = typer.Option(Path("data/models/generator"), "--output"),
    epochs: float = typer.Option(1.0, "--epochs", min=0.1),
    batch_size: int = typer.Option(1, "--batch-size", min=1),
    gradient_accumulation: int = typer.Option(8, "--gradient-accumulation", min=1),
    max_length: int = typer.Option(2048, "--max-length", min=256),
    use_lora: bool = typer.Option(True, "--lora/--full-finetune"),
    lora_r: int = typer.Option(16, "--lora-r", min=1),
    fp16: bool = typer.Option(False, "--fp16"),
    bf16: bool = typer.Option(False, "--bf16"),
) -> None:
    result = train_generator(
        dataset_dir,
        output_dir,
        base_model=base_model,
        epochs=epochs,
        batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation,
        max_length=max_length,
        use_lora=use_lora,
        lora_r=lora_r,
        fp16=fp16,
        bf16=bf16,
    )
    _print_json(result)


@app.command("eval-retrieval")
def eval_retrieval(
    evaluation_file: Path = typer.Argument(..., exists=True, dir_okay=False),
    output: Path | None = typer.Option(None, "--output"),
    max_examples: int | None = typer.Option(None, "--max-examples"),
) -> None:
    result = evaluate_retrieval(
        RAGService(get_runtime()),
        evaluation_file,
        output_path=output,
        max_examples=max_examples,
    )
    summary = {key: value for key, value in result.items() if key != "details"}
    _print_json(summary)


@app.command("stats")
def stats() -> None:
    runtime = get_runtime()
    _print_json({"runtime": runtime.health(), "ingestion": runtime.state.stats()})


@app.command("health")
def health() -> None:
    _print_json(get_runtime().health())
