# Arquitectura técnica

## Principios

1. **Fuente trazable**: cada chunk conserva norma, sección, fechas y URL.
2. **Modelo canónico propio**: los parsers no dependen de un framework RAG externo.
3. **Idempotencia**: la huella incluye contenido, backend, colección, embedding y chunking.
4. **Sustitución de adaptadores**: embeddings, vector store y generador implementan contratos pequeños.
5. **Degradación útil**: el sistema funciona con hash/memoria y sin LLM para pruebas.
6. **Separación legal**: el consolidado se marca siempre como informativo.

## Modelos

### `LegalDocument`

Representa una norma o archivo local normalizado. Campos principales:

- `id`, `source`, `title`;
- `source_url`, `eli_url`;
- `publication_date`, `effective_date`, `updated_at`, normalizados a ISO;
- `official`, `consolidated_informative`;
- `sections[]` y `metadata`.

### `LegalSection`

Unidad semántica original: artículo, precepto, disposición, bloque o página.

### `Chunk`

Unidad indexable. Nunca cruza el límite de una `LegalSection`. Su propiedad
`embedding_text` concatena título de norma, título de sección y texto.

## Flujo de ingesta

```mermaid
sequenceDiagram
    participant C as CLI/API
    participant I as IngestionService
    participant B as BoeClient/LocalLoader
    participant P as Parser
    participant S as StateStore
    participant E as Embedder
    participant V as VectorStore
    participant R as Repository

    C->>I: ingest(...)
    I->>B: obtener bytes/archivo
    B-->>I: contenido + metadatos
    I->>P: parsear
    P-->>I: LegalDocument
    I->>S: comprobar huella
    alt documento vigente
        S-->>I: current
        I-->>C: skipped
    else nuevo o cambiado
        I->>I: chunk_document
        I->>R: guardar JSON/JSONL
        I->>V: delete_document
        loop lotes
            I->>E: embed_documents
            E-->>I: vectores
            I->>V: upsert
        end
        I->>S: mark indexed
        I-->>C: indexed
    end
```

## Selección temporal del consolidado

Para cada `<bloque>` se enumeran sus `<version>`. Se elige la versión con mayor
`fecha_vigencia` —o `fecha_publicacion` como respaldo— no posterior a `as_of`. Sin
`as_of`, se selecciona la versión más reciente. Los bloques sin versión elegible se
omiten.

Esta lógica reconstruye una vista documental; no interpreta derogaciones implícitas ni
sustituye el análisis jurídico del BOE.

## Índices

### Qdrant

- Vector coseno.
- HNSW `m=16`, `ef_construct=128`.
- Payload completo del chunk.
- Índices keyword: `document_id`, `source`, `article_number`, `publication_date`.
- IDs UUIDv5 válidos como IDs de punto.

### pgvector

- Columna `vector(n)` validada en runtime.
- HNSW `vector_cosine_ops`.
- JSONB para payload y columnas separadas para filtros.
- Upsert transaccional por lotes.

## Recuperación

El score final sin cross-encoder es:

```text
score = (1 - lexical_weight) * dense_score_normalized
        + lexical_weight * lexical_score
```

El score denso coseno se transforma de `[-1, 1]` a `[0, 1]`. El score léxico usa
`token_set_ratio` e incrementa coincidencias explícitas de artículo. Con cross-encoder,
el score final mezcla 35 % del score híbrido y 65 % del reranker.

## Persistencia

- La base vectorial es reconstruible.
- `data/processed` es el corpus canónico procesado.
- SQLite sólo registra huellas/estado; no almacena los textos completos.
- `data/raw` evita descargas repetidas.
- Los modelos se cachean en un volumen Docker.

## Concurrencia

La API ejecuta consultas bloqueantes en el threadpool de FastAPI. Los trabajos de
ingesta usan un `ThreadPoolExecutor` limitado por `MAX_INGESTION_WORKERS`. Para un
cluster multi-worker debe sustituirse por una cola externa y un almacén compartido de
estado de trabajos.

## Riesgos conocidos y mitigaciones

- **Cambio de modelo con la misma dimensión**: usar una colección nueva.
- **Índice borrado con estado conservado**: ejecutar `--force`.
- **PDF con texto y OCR superpuesto**: OCR sólo bajo umbral de caracteres.
- **Fuga de dataset**: split por documento, no por chunk.
- **Alucinación del generador**: prompt restrictivo, citas y modo extractivo disponible.
- **SSRF**: `BoeClient` sólo descarga del host configurado del BOE.
- **Path traversal en API local**: sólo rutas interiores a `DATA_DIR`.
