# BOE RAG Legal

Proyecto autocontenido para descargar, normalizar, versionar, fragmentar, entrenar e
indexar normativa española procedente del BOE y documentos jurídicos propios. Incluye
API FastAPI, interfaz web mínima, CLI, generación de datasets, entrenamiento de
retriever y generador, OCR, evaluación y dos backends vectoriales intercambiables:
**Qdrant** y **PostgreSQL + pgvector**.

> **Aviso jurídico**  
> Los textos consolidados del BOE tienen carácter meramente informativo. Para efectos
> jurídicos debe verificarse el texto oficial publicado en el diario correspondiente.
> Las respuestas de este sistema son información documental y no asesoramiento
> jurídico.

> **Atribución de datos**  
> Basado en datos de la Agencia Estatal Boletín Oficial del Estado.

## Qué incluye

- Ingesta del sumario diario del BOE mediante la API oficial.
- Ingesta del catálogo y texto completo de legislación consolidada.
- Selección de la versión de cada bloque vigente en una fecha concreta con `--as-of`.
- Descarga cacheada con TTL por fuente, reintentos, limitación conservadora e idempotencia.
- Ingesta local de PDF, DOCX, TXT, Markdown, HTML, XML e imágenes.
- Extracción nativa de PDF y OCR selectivo sólo en páginas con poco texto.
- Tesseract español/inglés incluido; imagen opcional con PaddleOCR.
- Chunking jurídico por artículo/bloque con metadatos de publicación y vigencia.
- Embeddings multilingües con `BAAI/bge-m3` por defecto o embeddings hash para pruebas.
- Índice HNSW en Qdrant o pgvector, con filtros por fuente, norma, artículo y fecha.
- Recuperación densa + reordenación léxica + cross-encoder opcional.
- RAG extractivo sin LLM o generación local con Ollama/OpenAI-compatible.
- API REST, Swagger, métricas Prometheus y trabajos de ingesta asíncronos.
- Datasets JSONL para retrieval, SFT de generador y evaluación.
- Entrenamiento de bi-encoder con Sentence Transformers.
- Entrenamiento causal LoRA o completo con Transformers/PEFT.
- Evaluación con Recall@k, MRR y nDCG.
- Docker Compose, WSL2, GPU NVIDIA opcional y Makefile.
- Pruebas unitarias con fixtures representativos de las estructuras oficiales.

## Arquitectura

```mermaid
flowchart LR
    BOE1[API sumarios BOE] --> DL[Descarga + caché]
    BOE2[API legislación consolidada] --> DL
    LOCAL[PDF / DOCX / HTML / imágenes] --> EX[Extractor + OCR selectivo]
    DL --> PARSE[Parsers BOE]
    EX --> NORM[Normalización]
    PARSE --> NORM
    NORM --> CHUNK[Chunking jurídico]
    CHUNK --> REPO[(JSON/JSONL procesado)]
    CHUNK --> EMB[Embeddings]
    EMB --> Q[(Qdrant)]
    EMB --> PG[(PostgreSQL + pgvector)]
    REPO --> DS[Dataset builder]
    DS --> TRAIN1[Fine-tuning retriever]
    DS --> TRAIN2[SFT / LoRA generador]
    Q --> RET[Retriever híbrido]
    PG --> RET
    RET --> RERANK[Reranker opcional]
    RERANK --> RAG[RAG con citas]
    RAG --> API[FastAPI + UI + CLI]
```

La capa `VectorStore` abstrae ambos motores. El mismo código de ingesta, consulta y
evaluación funciona con Qdrant, pgvector o el backend en memoria usado por las pruebas.

## Inicio rápido en WSL2

### 1. Preparar Windows y Docker Desktop

En PowerShell como administrador:

```powershell
wsl --update
wsl --install -d Ubuntu-24.04
wsl --shutdown
```

Instala Docker Desktop, activa el motor WSL2 y habilita la integración con la
distribución Ubuntu. Después abre Ubuntu y verifica:

```bash
wsl.exe --version
docker version
docker compose version
```

Guarda el proyecto en el sistema de archivos Linux de WSL, no en `/mnt/c`, para evitar
la penalización de I/O de los bind mounts:

```bash
mkdir -p ~/projects
cd ~/projects
unzip /mnt/c/Users/TU_USUARIO/Downloads/boe-rag-legal-completo.zip
cd boe-rag-legal
```

La plantilla `.wslconfig.example` permite limitar memoria, CPU y swap. Si la usas,
cópiala a `C:\Users\TU_USUARIO\.wslconfig`, ajusta los valores y ejecuta
`wsl --shutdown`.

### 2. Configurar

```bash
make init
nano .env
```

`make init` copia `.env.example`, detecta el UID/GID de tu usuario WSL y los aplica al
usuario no privilegiado del contenedor; así los bind mounts de `data/` siguen siendo
escribibles sin ejecutar la API como `root`. Como mínimo, cambia `BOE_USER_AGENT` por un
identificador con un contacto real. Para un primer arranque no hace falta modificar el
resto.

### 3. Arrancar con Qdrant

```bash
make up-qdrant
make health
```

La primera carga de `BAAI/bge-m3` descarga el modelo en el volumen `model_cache`.
Después ingesta el corpus base:

```bash
make ingest-core
make query Q='¿Qué establece el artículo 14 de la Constitución Española?'
```

Servicios locales:

- Aplicación: `http://127.0.0.1:8000`
- Swagger/OpenAPI: `http://127.0.0.1:8000/docs`
- Qdrant: `http://127.0.0.1:6333/dashboard`
- Métricas: `http://127.0.0.1:8000/metrics`

### 4. Arrancar con pgvector

```bash
make down
make up-pgvector
make health
make ingest-core
```

Al cambiar de backend, colección, modelo de embedding o configuración de chunking, la
huella de indexación cambia y los documentos se vuelven a indexar. Si has borrado sólo
el volumen vectorial pero conservas `data/state`, ejecuta la ingesta con `--force`.

### 5. Añadir un LLM local con Ollama

```bash
make down
make up-ollama
make ollama-pull MODEL=qwen3:8b
make query Q='Resume los requisitos del procedimiento administrativo común'
```

`LLM_PROVIDER=none` es el valor predeterminado y devuelve una respuesta extractiva con
citas. Esto permite validar recuperación y trazabilidad antes de introducir generación.
Con un LLM configurado, si este falla (caído, timeout, error HTTP, respuesta vacía o mal
formada) `/api/v1/query` devuelve igualmente la respuesta extractiva con
`model: "extractive/fallback"` y un aviso en `warning`; `LLM_FALLBACK_EXTRACTIVE=false`
devuelve el error en su lugar. Si la recuperación no devuelve ningún fragmento (índice
vacío o filtros sin coincidencias) no se llama al LLM: la respuesta indica que no hay
respaldo documental, sin citas y con `model: "extractive/no-llm"`.

## GPU NVIDIA en WSL2

Requisitos: una GPU NVIDIA compatible, controladores Windows recientes con soporte WSL,
WSL actualizado y Docker Desktop usando el backend WSL2. Comprueba primero:

```bash
nvidia-smi
docker run --rm --gpus all nvidia/cuda:12.8.1-base-ubuntu22.04 nvidia-smi
```

Arranque con GPU para embeddings y Ollama:

```bash
make up-gpu
make ollama-pull MODEL=qwen3:8b
```

El overlay `compose.gpu.yml` instala PyTorch desde el índice CUDA 12.8 y establece
`EMBEDDING_DEVICE=cuda`. Se puede cambiar con:

```bash
TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128 make build-gpu
```

El controlador del host debe ser compatible con la versión CUDA de la rueda. No
instales un controlador Linux NVIDIA dentro de WSL2; el acceso a la GPU se expone desde
Windows.

## Fuentes BOE implementadas

### Sumario diario

Endpoint utilizado:

```text
GET /datosabiertos/api/boe/sumario/{AAAAMMDD}
Accept: application/xml
```

El parser recorre la jerarquía diario → sección → departamento → epígrafe → elemento y
conserva:

- identificador `BOE-A-...`;
- título;
- sección, departamento y epígrafe;
- URL XML, HTML y PDF;
- fecha de publicación.

Comandos:

```bash
make ingest-day DATE=2026-06-20
make ingest-range FROM=2026-06-01 TO=2026-06-20
```

Con la CLI se pueden filtrar secciones:

```bash
docker compose exec api boe-rag ingest-day 2026-06-20 \
  --section 'Disposiciones generales' \
  --section 'Ministerio de Justicia'
```

Para pruebas o lotes acotados:

```bash
docker compose exec api boe-rag ingest-day 2026-06-20 --max-items 25
```

### Legislación consolidada

Endpoints utilizados:

```text
GET /datosabiertos/api/legislacion-consolidada
GET /datosabiertos/api/legislacion-consolidada/id/{BOE-ID}
```

El listado admite `from`, `to`, `query`, `offset` y `limit`. La API exige que `query`
sea una cadena JSON: la CLI acepta texto simple y lo convierte automáticamente a una
búsqueda `texto:"…"`; también admite expresiones avanzadas como `titulo:transparencia`
o un objeto JSON completo. El parser selecciona por bloque la versión más reciente cuya
`fecha_vigencia` o `fecha_publicacion` no sea posterior a `--as-of` —o a la fecha actual
si se omite—, descarta versiones futuras y respeta `fecha_caducidad`. Todas las fechas se
guardan en ISO (`AAAA-MM-DD`) aunque el BOE las entregue como `AAAAMMDD`.

Corpus inicial:

```bash
make ingest-core
```

Los identificadores se encuentran en `configs/core_laws.txt`. Puedes editar ese archivo
sin tocar código. El catálogo y los textos consolidados tienen TTL de caché (15 minutos y
6 horas por defecto), por lo que una ingesta periódica vuelve a consultar cambios sin exigir
`--force`; los originales publicados se conservan como recursos inmutables.

Identificadores concretos:

```bash
docker compose exec api boe-rag ingest-ids \
  BOE-A-1978-31229 \
  BOE-A-2015-10565 \
  BOE-A-2018-16673
```

Foto histórica a una fecha:

```bash
docker compose exec api boe-rag ingest-ids \
  BOE-A-2015-10565 --as-of 2024-01-01 --force
```

Catálogo actualizado en un intervalo:

```bash
make ingest-consolidated FROM=2026-06-01 TO=2026-06-20 LIMIT=500
```

Consulta textual del catálogo:

```bash
docker compose exec api boe-rag ingest-consolidated \
  --query 'protección de datos' --limit 100
```

`--limit -1` recorre todos los resultados paginando. Úsalo con criterio y mantén un
intervalo de petición respetuoso.

## Ingesta local y OCR

Copia documentos a `data/inbox` desde WSL:

```bash
cp ~/documentos/contrato.pdf data/inbox/
cp ~/documentos/informe.docx data/inbox/
make ingest-local
```

Formatos soportados:

| Formato | Estrategia |
|---|---|
| PDF | PyMuPDF; OCR por página cuando el texto extraído es insuficiente |
| DOCX | Párrafos, estilos de título y tablas |
| HTML/XML | Encabezados, párrafos, listas, citas y tablas |
| TXT/MD/RST/CSV | Lectura UTF-8 tolerante |
| PNG/JPEG/TIFF/WebP/BMP | OCR completo |

Configuración relevante:

```dotenv
OCR_BACKEND=auto
OCR_LANGUAGES=spa+eng
OCR_MIN_TEXT_CHARS_PER_PAGE=80
OCR_DPI=220
```

Modos:

- `auto`: usa Tesseract si está disponible y degrada sin interrumpir la ingesta.
- `tesseract`: exige Tesseract.
- `paddle`: exige la imagen opcional.
- `off`: nunca ejecuta OCR.

Imagen PaddleOCR CPU reproducible (`PaddleOCR 3.7.0` y `PaddlePaddle 3.3.1`):

```bash
make build-paddle
```

Para usarla en la API, cambia temporalmente la imagen del servicio `api` a
`boe-rag-legal:paddle` o ejecuta:

```bash
docker run --rm -it \
  --env-file .env \
  -e OCR_BACKEND=paddle \
  -v "$PWD/data:/app/data" \
  -v "$PWD/configs:/app/configs:ro" \
  boe-rag-legal:paddle \
  boe-rag ingest-local /app/data/inbox
```

La implementación no aplica OCR a páginas que ya contienen texto suficiente. Esto
reduce coste, duplicados y errores de reconocimiento.

## Normalización y chunking jurídico

Cada documento normalizado contiene una lista de secciones. En legislación consolidada,
cada sección corresponde a un bloque de la API y conserva:

- identificador de norma y bloque;
- título y tipo de bloque;
- número de artículo cuando puede inferirse;
- fecha de publicación y fecha de vigencia de la versión;
- fecha de actualización del consolidado;
- ELI y URL de origen;
- estado de consolidación y materias;
- marca `consolidated_informative=true`.

El chunker nunca mezcla secciones distintas. Una sección grande se divide en ventanas
de palabras con solapamiento:

```dotenv
CHUNK_SIZE_WORDS=420
CHUNK_OVERLAP_WORDS=70
MIN_CHUNK_WORDS=35
```

Los IDs de chunk son UUIDv5 deterministas. Reprocesar el mismo texto produce los mismos
IDs, lo que facilita upserts, evaluación y datasets reproducibles.

Los artefactos intermedios quedan en:

```text
data/raw/                 respuestas BOE cacheadas
data/processed/documents documentos normalizados JSON
data/processed/chunks    chunks JSONL
data/state/               registro SQLite de idempotencia
data/datasets/            datasets de entrenamiento
data/evaluation/          informes de evaluación
```

## Embeddings y dimensiones

Configuración predeterminada:

```dotenv
EMBEDDING_PROVIDER=sentence_transformers
EMBEDDING_MODEL=BAAI/bge-m3
EMBEDDING_DIMENSION=1024
EMBEDDING_DEVICE=auto
EMBEDDING_NORMALIZE=true
```

El adaptador usa `encode_document` y `encode_query` cuando el modelo los expone. Si la
dimensión real no coincide con `EMBEDDING_DIMENSION`, el proceso falla antes de escribir
vectores para evitar una colección inconsistente.

Para ejecutar pruebas sin descargar modelos:

```dotenv
EMBEDDING_PROVIDER=hash
EMBEDDING_DIMENSION=256
VECTOR_BACKEND=memory
```

El embedding hash es determinista y sirve para tests/smoke; no debe usarse como modelo
de recuperación de producción.

Al cambiar el modelo o la dimensión, usa una colección nueva:

```dotenv
EMBEDDING_MODEL=otro/modelo
EMBEDDING_DIMENSION=768
COLLECTION_NAME=boe_legal_chunks_v2
```

## Qdrant

El proyecto crea la colección automáticamente con distancia coseno, HNSW y payload en
disco. También crea índices de payload para norma, fuente, artículo y fecha.

```dotenv
VECTOR_BACKEND=qdrant
QDRANT_URL=http://qdrant:6333
COLLECTION_NAME=boe_legal_chunks
```

La imagen Compose está fijada a `qdrant/qdrant:v1.18.3`. Para producción, fija además
el digest de imagen, configura autenticación/TLS y no expongas los puertos de Qdrant a
una red no confiable.

## PostgreSQL + pgvector

El servicio usa `pgvector/pgvector:0.8.7-pg18-trixie`. Por tratarse de PostgreSQL 18, el
volumen persistente se monta en `/var/lib/postgresql`, conforme al layout de la imagen
oficial. La aplicación crea la extensión, tabla, índices B-tree y HNSW automáticamente,
y comprueba la dimensión `vector(n)` existente.

```dotenv
VECTOR_BACKEND=pgvector
POSTGRES_DSN=postgresql://boe:boe@postgres:5432/boe_rag
COLLECTION_NAME=boe_legal_chunks
```

La tabla usa `JSONB` para conservar el chunk completo y columnas separadas para filtros
frecuentes. `migrations/001_pgvector.sql` documenta el esquema de referencia.

Al cambiar a una imagen con una versión nueva de pgvector sobre un volumen existente, la
aplicación no actualiza la extensión (`CREATE EXTENSION IF NOT EXISTS` no la toca):
ejecuta una vez `ALTER EXTENSION vector UPDATE;` en la base de datos.

Cambia las credenciales predeterminadas antes de cualquier despliegue compartido:

```dotenv
POSTGRES_USER=usuario_largo
POSTGRES_PASSWORD=secreto_aleatorio
POSTGRES_DB=boe_rag
```

## Recuperación y reranking

Flujo de consulta:

1. Embedding de consulta.
2. Recuperación de `RETRIEVAL_CANDIDATE_K` candidatos.
3. Score léxico por solapamiento de términos y referencia explícita de artículo.
4. Mezcla del score denso y léxico.
5. Cross-encoder opcional.
6. Selección de `RETRIEVAL_TOP_K` fragmentos.

```dotenv
RETRIEVAL_TOP_K=8
RETRIEVAL_CANDIDATE_K=30
LEXICAL_RERANK_WEIGHT=0.25
RERANKER_MODEL=
```

Para activar un reranker multilingüe:

```dotenv
RERANKER_MODEL=BAAI/bge-reranker-v2-m3
RERANKER_DEVICE=auto
```

El cross-encoder aumenta latencia y calidad. Mide con el conjunto de evaluación antes
de activarlo de forma permanente.

## Generación RAG

### Sin LLM

```dotenv
LLM_PROVIDER=none
```

La respuesta combina extractos relevantes y conserva citas `[n]`. Es la ruta recomendada
para validar ingesta y retrieval.

### Ollama

La imagen está fijada a `ollama/ollama:0.30.11` mediante `OLLAMA_IMAGE`; puedes cambiar
la etiqueta explícitamente en `.env`.

```dotenv
OLLAMA_IMAGE=ollama/ollama:0.30.11
LLM_PROVIDER=ollama
LLM_MODEL=qwen3:8b
LLM_BASE_URL=http://ollama:11434
```

### API OpenAI-compatible local o remota

```dotenv
LLM_PROVIDER=openai_compatible
LLM_MODEL=nombre-del-modelo
LLM_BASE_URL=http://host.docker.internal:1234
LLM_API_KEY=
```

El prompt se encuentra en `configs/prompts/system.txt`. Impone respuesta basada en
contexto, citas, separación entre texto oficial y consolidado, y aviso jurídico.

## API REST

La autenticación es opcional en desarrollo. Si defines `API_KEY`, los endpoints de
consulta exigen `X-API-Key` y la ingesta (`/api/v1/ingest/*`) pasa a exigir una
`ADMIN_API_KEY` distinta: la clave de consulta no vale para ingerir y, mientras
`ADMIN_API_KEY` esté vacía, esos endpoints responden 503. En producción
(`APP_ENV=production`) las dos claves son obligatorias.

### Buscar fragmentos

```bash
curl -sS http://127.0.0.1:8000/api/v1/search \
  -H 'Content-Type: application/json' \
  -H "X-API-Key: $API_KEY" \
  -d '{
    "query": "plazo para interponer recurso de alzada",
    "top_k": 8,
    "filters": {
      "source": "boe_consolidated",
      "document_ids": ["BOE-A-2015-10565"]
    }
  }' | python3 -m json.tool
```

### Preguntar al RAG

```bash
curl -sS http://127.0.0.1:8000/api/v1/query \
  -H 'Content-Type: application/json' \
  -H "X-API-Key: $API_KEY" \
  -d '{
    "query": "¿Cuál es el plazo para resolver un recurso de alzada?",
    "top_k": 8
  }' | python3 -m json.tool
```

La respuesta incluye `answer`, `citations`, score, extracto, URL, tiempos, modelo y
aviso jurídico.

### Crear un trabajo de ingesta

```bash
JOB_ID=$(curl -sS http://127.0.0.1:8000/api/v1/ingest/consolidated \
  -H 'Content-Type: application/json' \
  -H "X-API-Key: $ADMIN_API_KEY" \
  -d '{
    "identifiers": ["BOE-A-1978-31229", "BOE-A-2015-10565"],
    "force": false
  }' | python3 -c 'import json,sys; print(json.load(sys.stdin)["id"])')

curl -sS -H "X-API-Key: $API_KEY" \
  "http://127.0.0.1:8000/api/v1/jobs/$JOB_ID" | python3 -m json.tool
```

Los endpoints de ingesta son:

```text
POST /api/v1/ingest/day
POST /api/v1/ingest/range
POST /api/v1/ingest/consolidated
POST /api/v1/ingest/local
GET  /api/v1/jobs/{id}
```

Por seguridad, la API sólo permite ingesta local desde rutas interiores a `DATA_DIR` y
no expone rutas absolutas del sistema de archivos en chunks ni citas.

## Generación de datasets

Después de ingerir documentos:

```bash
make dataset
make dataset-validate
```

Salida predeterminada: `data/datasets/boe_legal`.

| Archivo | Uso |
|---|---|
| `corpus.jsonl` | Corpus canónico por chunk |
| `retrieval_train.jsonl` | Entrenamiento bi-encoder |
| `retrieval_validation.jsonl` | Validación retrieval |
| `retrieval_test.jsonl` | Prueba retrieval |
| `rag_sft_*.jsonl` | Conversaciones system/user/assistant para SFT |
| `eval_*.jsonl` | Queries, chunks relevantes y respuesta de referencia |
| `manifest.json` | Conteos, configuración, atribución y splits |

El split es determinista por `document_id`: 80 % train, 10 % validation y 10 % test. Un
documento nunca aparece en más de un split, evitando fuga entre artículos de la misma
norma.

Cada ejemplo retrieval contiene:

```json
{
  "id": "...",
  "query": "¿Qué establece el artículo 14 de la Constitución Española?",
  "anchor": "...",
  "positive": "título + sección + texto",
  "positive_chunk_id": "...",
  "positive_document_id": "BOE-A-1978-31229",
  "negative": "...",
  "negatives": ["..."],
  "negative_chunk_ids": ["..."]
}
```

Las preguntas y respuestas iniciales son extractivas y deterministas. Son una base de
entrenamiento, no un gold set jurídico definitivo. Para una evaluación seria, revisa y
anota manualmente una muestra representativa con juristas.

Opciones:

```bash
docker compose exec api boe-rag dataset-build \
  --output /app/data/datasets/boe_legal \
  --examples-per-chunk 2 \
  --hard-negatives 3
```

## Entrenar el retriever

```bash
make train-retriever
```

Equivalente:

```bash
docker compose exec api boe-rag train-retriever \
  /app/data/datasets/boe_legal \
  --base-model BAAI/bge-m3 \
  --output /app/data/models/retriever \
  --epochs 1 \
  --batch-size 8 \
  --learning-rate 0.00002
```

Se usa `MultipleNegativesRankingLoss`. El modelo final queda en
`data/models/retriever/final`. Para indexar con él:

```dotenv
EMBEDDING_MODEL=/app/data/models/retriever/final
EMBEDDING_DIMENSION=1024
COLLECTION_NAME=boe_legal_chunks_retriever_v1
```

Reinicia y reingesta. No reutilices una colección creada con otro modelo aunque la
dimensión coincida.

## Entrenar el generador con LoRA

El proyecto prepara `rag_sft_train.jsonl` y contiene una ruta de entrenamiento causal
con Transformers/PEFT:

```bash
make train-generator \
  BASE_MODEL=Qwen/Qwen3-4B-Instruct-2507 \
  GENERATOR_OUT=/app/data/models/generator
```

CLI completa:

```bash
docker compose exec api boe-rag train-generator \
  /app/data/datasets/boe_legal \
  --base-model Qwen/Qwen3-4B-Instruct-2507 \
  --output /app/data/models/generator \
  --epochs 1 \
  --batch-size 1 \
  --gradient-accumulation 8 \
  --max-length 2048 \
  --lora \
  --lora-r 16 \
  --bf16
```

La compatibilidad, licencia y VRAM dependen del modelo elegido. El SFT no sustituye el
RAG: debe seguir recuperando fuentes y citándolas. Evalúa especialmente alucinaciones,
fidelidad de citas, vigencia y abstención.

## Evaluación

```bash
make eval-retrieval
cat data/evaluation/retrieval.json | python3 -m json.tool
```

Métricas:

- Recall@1/3/5/10.
- Mean Reciprocal Rank.
- nDCG@10.
- Detalle por query con ranking de chunks.

También puedes limitar una ejecución:

```bash
docker compose exec api boe-rag eval-retrieval \
  /app/data/datasets/boe_legal/eval_test.jsonl \
  --max-examples 100 \
  --output /app/data/evaluation/sample.json
```

Compara al menos:

1. modelo base;
2. retriever ajustado;
3. sin/con reranker;
4. distintos tamaños y solapamientos;
5. Qdrant y pgvector con el mismo corpus y parámetros.

## Makefile

```text
make init                  crea .env, adapta UID/GID y directorios
make build                 construye la API
make build-gpu             construye PyTorch CUDA
make build-paddle          añade PaddleOCR CPU
make up-qdrant             API + Qdrant
make up-pgvector           API + PostgreSQL/pgvector
make up-ollama             API + Qdrant + Ollama
make up-gpu                API + Qdrant + Ollama con GPU
make down                  detiene todos los perfiles
make logs                  sigue logs
make shell                 abre shell de la API
make health                readiness
make smoke                 smoke test HTTP
make ingest-core           corpus base
make ingest-day DATE=...   sumario de un día
make ingest-range FROM=... TO=...
make ingest-consolidated FROM=... TO=... LIMIT=...
make ingest-local LOCAL_PATH=/app/data/inbox
make dataset               genera datasets
make dataset-validate      valida JSONL y splits
make train-retriever       ajusta embeddings
make train-generator BASE_MODEL=...
make eval-retrieval        métricas retrieval
make query Q='...'
make search Q='...'
make backup BACKEND=qdrant
make test                  pruebas locales
make test-docker           pruebas en target Docker
make lint                  Ruff + MyPy
```

## Variables principales

| Variable | Predeterminado | Descripción |
|---|---:|---|
| `VECTOR_BACKEND` | `qdrant` | `qdrant`, `pgvector` o `memory` |
| `COLLECTION_NAME` | `boe_legal_chunks` | Colección/tabla |
| `EMBEDDING_MODEL` | `BAAI/bge-m3` | Modelo de embeddings |
| `EMBEDDING_DIMENSION` | `1024` | Dimensión validada |
| `CHUNK_SIZE_WORDS` | `420` | Ventana por sección |
| `CHUNK_OVERLAP_WORDS` | `70` | Solapamiento |
| `RETRIEVAL_TOP_K` | `8` | Contextos finales |
| `RETRIEVAL_CANDIDATE_K` | `30` | Candidatos antes de rerank |
| `LLM_PROVIDER` | `none` | `none`, `ollama`, `openai_compatible` |
| `OCR_BACKEND` | `auto` | `auto`, `off`, `tesseract`, `paddle` |
| `BOE_REQUEST_INTERVAL_SECONDS` | `0.35` | Pausa local entre peticiones |
| `BOE_CONSOLIDATED_CACHE_TTL_SECONDS` | `21600` | Refresco máximo del consolidado |
| `API_KEY` | vacío | Clave de consulta opcional |
| `ADMIN_API_KEY` | vacío | Clave de ingesta; obligatoria si hay `API_KEY` o en producción |

Consulta `.env.example` para la lista completa.

## Observabilidad

Endpoints:

```text
GET /health/live     proceso vivo; no toca dependencias
GET /health/ready    modelo + índice preparados
GET /metrics         Prometheus
GET /api/v1/stats    corpus, índice y estado de ingesta
```

Los logs pueden emitirse como JSON en `APP_ENV=production`. Los contadores incluyen
peticiones, duración de queries y trabajos de ingesta.

## Backups

Qdrant:

```bash
make backup BACKEND=qdrant
```

Crea un snapshot de colección mediante la API de Qdrant, lo descarga y empaqueta los
JSON procesados, datasets, estado y configuración no secreta. El archivo `.env` se
excluye deliberadamente del backup; conserva las credenciales en un almacén cifrado.

pgvector:

```bash
make backup BACKEND=pgvector
```

Crea un `pg_dump -Fc` y el paquete de archivos. Los resultados se guardan en
`backups/<timestamp>/` con `SHA256SUMS`.

Antes de restaurar, detén la API y conserva la correspondencia entre modelo de embedding,
dimensión, colección y documentos procesados.

## Seguridad y producción

El Compose está orientado a desarrollo local y liga los puertos a `127.0.0.1`. Para un
despliegue real:

- Define `API_KEY` y `ADMIN_API_KEY` aleatorias y distintas.
- Coloca un reverse proxy con TLS, límites de cuerpo y rate limiting.
- No publiques Qdrant, PostgreSQL u Ollama directamente.
- Activa autenticación de Qdrant y TLS si sale de una red privada.
- Cambia las credenciales PostgreSQL y usa secretos, no `.env` en el repositorio.
- Ejecuta más de un worker de API sólo después de externalizar la cola de trabajos; el
  gestor incluido es en memoria por proceso.
- Fija imágenes por digest y congela dependencias para releases.
- Restringe la salida de red y valida modelos descargados.
- Mantén `trust_remote_code` desactivado; este código no lo habilita.
- Revisa permisos y retención si los documentos locales contienen datos personales.
- Implementa borrado/rectificación en el corpus para obligaciones de privacidad.
- No uses respuestas RAG como decisión automatizada sin revisión humana.

## Pruebas

Local, sin descargar embeddings ni arrancar bases de datos:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
make test
```

Docker:

```bash
make test-docker
```

La suite cubre:

- sumario y contexto jerárquico;
- XML oficial por artículos;
- consolidado, fechas BOE normalizadas y selección histórica de versión;
- serialización de consultas del catálogo según el formato JSON oficial;
- solapamiento y metadatos de chunks;
- embeddings hash y recuperación en memoria;
- idempotencia de ingesta;
- construcción y validación de datasets;
- carga local;
- RAG extractivo con citas;
- liveness sin dependencia vectorial.

## Integración en un RAG existente

Este ZIP funciona de forma independiente. Para incorporarlo a un repositorio existente,
los puntos de extensión son deliberadamente pequeños:

- `boe_rag.sources.BoeClient`: descarga/caché.
- `boe_rag.parsers.*`: convierte XML a `LegalDocument`.
- `boe_rag.processing.LegalChunker`: produce `Chunk`.
- `boe_rag.embeddings.Embedder`: interfaz de embeddings.
- `boe_rag.vectorstores.VectorStore`: contrato Qdrant/pgvector.
- `boe_rag.ingest.IngestionService`: orquestación idempotente.
- `boe_rag.rag.RAGService`: retrieval, rerank y generación.

Puedes sustituir cualquiera de estos adaptadores conservando los modelos Pydantic. El
formato canónico evita acoplar el parser del BOE a LangChain, LlamaIndex u otro framework.
Consulta `docs/INTEGRATION.md`.

## Árbol del proyecto

```text
.
├── configs/
│   ├── core_laws.txt
│   └── prompts/system.txt
├── data/
│   ├── raw/ processed/ inbox/ datasets/ models/ state/ evaluation/
├── docs/
│   ├── API.md ARCHITECTURE.md INTEGRATION.md
│   ├── DATA_GOVERNANCE.md
│   └── VALIDATION.md
├── dist/boe_rag_legal-1.0.0-py3-none-any.whl
├── migrations/001_pgvector.sql
├── scripts/
├── src/boe_rag/
│   ├── sources/ parsers/ processing/ embeddings/ vectorstores/
│   ├── ingest.py dataset.py training.py evaluation.py
│   ├── rag.py reranker.py llm.py api.py cli.py
│   └── static/index.html
├── tests/fixtures/
├── Dockerfile
├── Dockerfile.paddle
├── docker-compose.yml
├── compose.gpu.yml
├── Makefile
├── pyproject.toml
├── NOTICE.md
├── MANIFEST.sha256
└── README.md
```

## Problemas frecuentes

### `connection refused` a Qdrant o PostgreSQL

Comprueba el perfil y logs:

```bash
make ps
make logs
docker compose --profile qdrant logs qdrant
docker compose --profile pgvector logs postgres
```

### Readiness tarda en responder

La primera llamada carga el modelo de embeddings. Revisa espacio en disco, memoria y
acceso a Hugging Face. El modelo se cachea en un volumen nombrado.

### Dimensión vectorial incompatible

Mensaje típico: colección `1024`, configuración `768`. Cambia `COLLECTION_NAME` o elimina
la colección sólo si puedes reconstruirla. No fuerces vectores de dimensiones distintas.

### La ingesta se omite después de borrar el índice

El estado SQLite sigue marcando los documentos como actuales. Ejecuta `--force` o elimina
`data/state/ingestion.sqlite3` si deseas reconstruir todo.

### Docker lento en WSL2

Mueve el proyecto de `/mnt/c/...` a `~/projects/...`. Mantén modelos y bases en volúmenes
Docker o dentro del filesystem Linux.

### OCR devuelve poco texto

Sube `OCR_DPI`, comprueba `tesseract --list-langs` y prueba `OCR_BACKEND=paddle`. No se
recomienda aumentar el DPI sin límite: el coste de RAM y tiempo crece rápidamente.

### Out of memory al entrenar

Reduce `--batch-size`, aumenta `--gradient-accumulation`, reduce `--max-length`, usa LoRA
y selecciona un modelo menor. En GPU compatible, activa `--bf16`.

### No aparecen resultados en validation/test

Con un corpus muy pequeño, el hash por documento puede dejar un split vacío. Ingesta más
normas o construye un conjunto de evaluación curado aparte; no muevas artículos de la
misma norma entre splits.

## Condiciones de reutilización y licencia

El código se distribuye bajo licencia MIT. Los datos descargados no se relicencian por
este repositorio. Revisa las condiciones de reutilización de la Agencia Estatal BOE.

La aplicación conserva la atribución y el aviso del texto consolidado en metadatos y
respuestas. No usa logotipos ni pretende carácter oficial. `NOTICE.md` resume estas
obligaciones.

## Referencias oficiales

BOE:

- API de datos abiertos: https://www.boe.es/datosabiertos/api/api.php
- Especificación de sumarios: https://www.boe.es/datosabiertos/documentos/APIsumarioBOE.pdf
- Especificación de legislación consolidada: https://www.boe.es/datosabiertos/documentos/APIconsolidada.pdf
- Condiciones de reutilización: https://www.boe.es/datosabiertos/condiciones_uso.php
- Preguntas frecuentes de legislación consolidada: https://www.boe.es/buscar/faq.php

Infraestructura y modelos:

- Docker Desktop + WSL2 GPU: https://docs.docker.com/desktop/features/gpu/
- Docker Desktop WSL: https://docs.docker.com/desktop/features/wsl/
- Microsoft: almacenamiento de archivos WSL: https://learn.microsoft.com/windows/wsl/filesystems
- Qdrant quickstart: https://qdrant.tech/documentation/quickstart/
- Qdrant releases: https://github.com/qdrant/qdrant/releases
- pgvector: https://github.com/pgvector/pgvector
- Sentence Transformers: https://www.sbert.net/
- BGE-M3: https://huggingface.co/BAAI/bge-m3
- PaddleOCR: https://github.com/PaddlePaddle/PaddleOCR
- Ollama Docker: https://github.com/ollama/ollama/blob/main/docs/docker.md

Referencias verificadas durante la preparación del proyecto el **20 de junio de 2026**.

### Aislamiento de las pruebas locales

La suite desactiva la lectura de `.env` antes de importar la API, utiliza
directorios temporales para datos/modelos y backends hash/memoria/sin LLM.
Así puede ejecutarse fuera de Docker sin crear `/app/data` ni utilizar la
configuración de servicios del desarrollador. La configuración de despliegue
de la aplicación permanece intacta.
