# Integración con un RAG existente

## Opción A: incorporar el paquete

Copia `src/boe_rag` a tu monorepo y añade las dependencias de `pyproject.toml`. Conserva
los modelos Pydantic y sustituye sólo la capa que ya tengas.

```python
from boe_rag.config import Settings
from boe_rag.runtime import Runtime
from boe_rag.ingest import IngestionService

settings = Settings(
    data_dir="/ruta/datos",
    vector_backend="qdrant",
    qdrant_url="http://qdrant:6333",
)
runtime = Runtime.build(settings)
with IngestionService(runtime) as ingestion:
    ingestion.ingest_ids(["BOE-A-1978-31229"])
runtime.close()
```

## Opción B: consumir la API

Mantén este servicio separado y llama a `/api/v1/search` desde tu orquestador. Esto
reduce dependencias de ML en el servicio principal y permite escalar ingesta/consulta de
forma independiente.

## Adaptar un vector store propio

Implementa `VectorStore`:

```python
class MiStore(VectorStore):
    def ensure_schema(self, dimension: int) -> None: ...
    def upsert(self, chunks, vectors) -> None: ...
    def delete_document(self, document_id: str) -> None: ...
    def search(self, vector, *, limit, filters=None): ...
    def count(self) -> int: ...
    def health(self) -> dict[str, object]: ...
```

Después modifica `vectorstores/factory.py` o inyecta la instancia en `Runtime`.

## Adaptar embeddings propios

Implementa `Embedder` con `embed_documents`, `embed_queries`, `dimension` y
`model_name`. La separación query/document permite modelos con instrucciones o rutas
diferentes.

## Usar LangChain o LlamaIndex

No es necesario transformar la ingesta. Lee `data/processed/chunks/*.jsonl` y convierte
cada `Chunk` al tipo de documento del framework. Conserva `id`, `document_id`,
`section_title`, `source_url`, fechas y `consolidated_informative`.

## Migrar un corpus previo

1. Convierte cada documento al modelo `LegalDocument`.
2. Pasa por `IngestionService.index_document`.
3. No escribas directamente vectores sin guardar JSON procesado y estado.
4. Usa una colección nueva si cambia el embedding.
5. Genera un dataset y ejecuta la evaluación antes de redirigir tráfico.

## Compatibilidad de metadatos

Los filtros operativos se basan en campos de primer nivel del `Chunk`. Metadatos libres
pueden añadirse a `metadata`, pero Qdrant/pgvector no crean índices automáticos para
ellos. Añade índices explícitos si necesitas filtrar por materia, departamento o rango.
