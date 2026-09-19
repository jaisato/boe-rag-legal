# Validación del paquete

Fecha de validación del artefacto: **20 de junio de 2026**.

## Comprobaciones ejecutadas

```bash
PYTHONPATH=src pytest -q
python -m compileall -q src tests
python -m pip wheel . --no-deps --no-build-isolation
python -c "import yaml; yaml.safe_load(open('docker-compose.yml'))"
python -c "import yaml; yaml.safe_load(open('compose.gpu.yml'))"
python -c "import yaml; yaml.safe_load(open('.github/workflows/ci.yml'))"
make help
boe-rag --help
# También: importación desde el wheel y `make init` en un directorio aislado.
```

Resultado de la suite incluida: **16 pruebas superadas**. Cubre parsers BOE, formatos de
fecha reales, consulta JSON del catálogo consolidado, selección histórica, chunking,
recuperación, idempotencia, datasets, documentos locales, RAG extractivo y liveness.

## Límites de esta validación

El entorno de construcción del ZIP no dispone de daemon Docker ni de salida de red DNS,
por lo que no se ejecutaron aquí un `docker compose up`, una descarga real del BOE, la
descarga de `BAAI/bge-m3` ni inferencia GPU/Ollama/PaddleOCR. Las pruebas de integración
locales para esos componentes quedan preparadas en `Makefile`, `scripts/smoke_test.sh` y
los healthchecks. Ejecuta, en WSL2 con Docker Desktop:

```bash
make init
make up-qdrant
make health
make ingest-day DATE=2026-06-20
make smoke
```

Para pgvector sustituye `make up-qdrant` por `make up-pgvector`.
