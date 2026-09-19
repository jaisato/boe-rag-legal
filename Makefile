SHELL := /bin/bash
.DEFAULT_GOAL := help
DC := docker compose
DC_ALL := $(DC) --profile qdrant --profile pgvector --profile llm
PYTHON ?= python3
DATE ?=
FROM ?=
TO ?=
Q ?=
LOCAL_PATH ?= /app/data/inbox
LIMIT ?= 100
DATASET ?= /app/data/datasets/boe_legal
MODEL_OUT ?= /app/data/models/retriever
GENERATOR_OUT ?= /app/data/models/generator
BASE_MODEL ?=
EVAL_FILE ?= /app/data/datasets/boe_legal/eval_test.jsonl

.PHONY: help init build build-gpu build-paddle up up-qdrant up-pgvector up-ollama up-gpu down restart ps logs shell test test-docker lint format health smoke ingest-core ingest-day ingest-range ingest-consolidated ingest-local dataset dataset-validate train-retriever train-generator eval-retrieval query search ollama-pull backup clean

help: ## Mostrar comandos disponibles.
	@awk 'BEGIN {FS = ":.*## "; printf "\nUso: make <objetivo> [VARIABLE=valor]\n\n"} /^[a-zA-Z0-9_.-]+:.*## / {printf "  %-24s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

init: ## Crear .env, adaptar UID/GID de WSL y preparar directorios persistentes.
	@test -f .env || cp .env.example .env
	@uid="$$(id -u)"; gid="$$(id -g)"; \
	  if grep -q '^HOST_UID=' .env; then sed -i -E "s/^HOST_UID=.*/HOST_UID=$$uid/" .env; else printf '\nHOST_UID=%s\n' "$$uid" >> .env; fi; \
	  if grep -q '^HOST_GID=' .env; then sed -i -E "s/^HOST_GID=.*/HOST_GID=$$gid/" .env; else printf 'HOST_GID=%s\n' "$$gid" >> .env; fi
	@mkdir -p data/{raw,processed,inbox,datasets,models,state,evaluation} backups
	@echo "Configuración lista en .env (HOST_UID=$$(id -u), HOST_GID=$$(id -g))"

build: init ## Construir la imagen de la API.
	$(DC) build api

build-gpu: init ## Construir la API con PyTorch CUDA 12.8.
	TORCH_INDEX_URL=$${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128} $(DC) -f docker-compose.yml -f compose.gpu.yml build api

build-paddle: build ## Crear imagen opcional con PaddleOCR CPU.
	docker build -f Dockerfile.paddle --build-arg BASE_IMAGE=boe-rag-legal:local -t boe-rag-legal:paddle .

up: up-qdrant ## Arrancar el perfil predeterminado (Qdrant).

up-qdrant: init ## Arrancar API + Qdrant.
	VECTOR_BACKEND=qdrant $(DC) --profile qdrant up -d --build qdrant api

up-pgvector: init ## Arrancar API + PostgreSQL/pgvector.
	VECTOR_BACKEND=pgvector $(DC) --profile pgvector up -d --build postgres api

up-ollama: init ## Arrancar Qdrant + API + Ollama.
	VECTOR_BACKEND=qdrant LLM_PROVIDER=ollama $(DC) --profile qdrant --profile llm up -d --build qdrant ollama api

up-gpu: init ## Arrancar API + Qdrant + Ollama con GPU NVIDIA.
	VECTOR_BACKEND=qdrant LLM_PROVIDER=ollama $(DC) -f docker-compose.yml -f compose.gpu.yml --profile qdrant --profile llm up -d --build qdrant ollama api

down: ## Detener todos los perfiles sin borrar los volúmenes.
	$(DC_ALL) down

restart: ## Reiniciar la API.
	$(DC) restart api

ps: ## Ver estado de servicios.
	$(DC_ALL) ps

logs: ## Seguir logs de la API.
	$(DC) logs -f --tail=200 api

shell: ## Abrir una shell dentro de la API.
	$(DC) exec api bash

test: ## Ejecutar pruebas en el entorno local.
	PYTHONPATH=src $(PYTHON) -m pytest

test-docker: init ## Ejecutar pruebas dentro de una imagen efímera.
	docker build --target test -t boe-rag-legal:test .
	docker run --rm boe-rag-legal:test python -m pytest

lint: ## Ejecutar Ruff y MyPy.
	$(PYTHON) -m ruff check src tests
	PYTHONPATH=src $(PYTHON) -m mypy src/boe_rag

format: ## Formatear código con Ruff.
	$(PYTHON) -m ruff format src tests
	$(PYTHON) -m ruff check --fix src tests

health: ## Consultar readiness usando el puerto publicado por Compose.
	@addr="$$(docker compose port api 8000 | head -n 1)"; \
	  test -n "$$addr" || (echo "La API no está arrancada" >&2; exit 1); \
	  curl -fsS "http://$$addr/health/ready" | $(PYTHON) -m json.tool

smoke: ## Ejecutar comprobación funcional básica contra la API.
	bash scripts/smoke_test.sh

ingest-core: ## Ingestar el corpus jurídico base configurado.
	$(DC) exec api boe-rag ingest-core

ingest-day: ## Ingestar un sumario. Ej.: make ingest-day DATE=2026-06-20
	@test -n "$(DATE)" || (echo "Falta DATE=AAAA-MM-DD"; exit 2)
	$(DC) exec api boe-rag ingest-day "$(DATE)"

ingest-range: ## Ingestar un rango. Ej.: make ingest-range FROM=2026-06-01 TO=2026-06-20
	@test -n "$(FROM)" -a -n "$(TO)" || (echo "Faltan FROM y TO"; exit 2)
	$(DC) exec api boe-rag ingest-range "$(FROM)" "$(TO)"

ingest-consolidated: ## Ingestar catálogo consolidado actualizado. Admite FROM, TO, LIMIT.
	$(DC) exec api boe-rag ingest-consolidated $(if $(FROM),--from "$(FROM)",) $(if $(TO),--to "$(TO)",) --limit "$(LIMIT)"

ingest-local: ## Ingestar documentos del contenedor. LOCAL_PATH=/app/data/inbox
	$(DC) exec api boe-rag ingest-local "$(LOCAL_PATH)"

dataset: ## Construir datasets retrieval/SFT/evaluación.
	$(DC) exec api boe-rag dataset-build --output "$(DATASET)"

dataset-validate: ## Validar formato y ausencia de fuga entre splits.
	$(DC) exec api boe-rag dataset-validate "$(DATASET)"

train-retriever: ## Ajustar el bi-encoder con el dataset generado.
	$(DC) exec api boe-rag train-retriever "$(DATASET)" --output "$(MODEL_OUT)"

train-generator: ## Ajustar un LLM causal con LoRA. Requiere BASE_MODEL.
	@test -n "$(BASE_MODEL)" || (echo "Falta BASE_MODEL=organizacion/modelo"; exit 2)
	$(DC) exec api boe-rag train-generator "$(DATASET)" --base-model "$(BASE_MODEL)" --output "$(GENERATOR_OUT)" --bf16

eval-retrieval: ## Calcular Recall@k, MRR y nDCG sobre el índice activo.
	$(DC) exec api boe-rag eval-retrieval "$(EVAL_FILE)" --output /app/data/evaluation/retrieval.json

query: ## Preguntar al RAG. Ej.: make query Q='¿Qué dice el artículo 14?'
	@test -n "$(Q)" || (echo "Falta Q='pregunta'"; exit 2)
	$(DC) exec api boe-rag ask "$(Q)"

search: ## Buscar fragmentos. Ej.: make search Q='protección de datos'
	@test -n "$(Q)" || (echo "Falta Q='consulta'"; exit 2)
	$(DC) exec api boe-rag search "$(Q)"

ollama-pull: ## Descargar LLM configurado. MODEL=qwen3:8b
	$(DC) --profile llm exec ollama ollama pull "$${MODEL:-qwen3:8b}"

backup: ## Crear copia de datos y snapshot/dump del backend. BACKEND=qdrant|pgvector
	bash scripts/backup.sh "$${BACKEND:-qdrant}"

clean: ## Borrar cachés locales, no los datos indexados.
	rm -rf .pytest_cache .ruff_cache .mypy_cache htmlcov .coverage
	find src tests -type d -name __pycache__ -prune -exec rm -rf {} +
