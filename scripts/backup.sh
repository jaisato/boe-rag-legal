#!/usr/bin/env bash
set -euo pipefail
BACKEND="${1:-qdrant}"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
DEST="backups/${STAMP}"
mkdir -p "${DEST}"

# Files needed to rebuild the index and datasets. Deliberately excludes .env,
# API keys and database passwords; back up secrets in an encrypted vault.
tar -czf "${DEST}/project-data.tgz" \
  data/processed data/state data/datasets data/evaluation configs .env.example

if [[ "${BACKEND}" == "pgvector" ]]; then
  docker compose --profile pgvector exec -T postgres sh -lc \
    'pg_dump -U "$POSTGRES_USER" -d "$POSTGRES_DB" -Fc' \
    > "${DEST}/pgvector.dump"
elif [[ "${BACKEND}" == "qdrant" ]]; then
  COLLECTION="$(
    docker compose exec -T api sh -lc \
      'printf "%s" "${COLLECTION_NAME:-boe_legal_chunks}"' 2>/dev/null \
      || printf '%s' 'boe_legal_chunks'
  )"
  QDRANT_ADDR="$(docker compose --profile qdrant port qdrant 6333 | head -n 1)"
  if [[ -z "${QDRANT_ADDR}" ]]; then
    echo "No se pudo determinar el puerto publicado de Qdrant" >&2
    exit 1
  fi
  RESPONSE="$(curl -fsS -X POST "http://${QDRANT_ADDR}/collections/${COLLECTION}/snapshots")"
  printf '%s\n' "${RESPONSE}" > "${DEST}/qdrant-snapshot-response.json"
  NAME="$(printf '%s' "${RESPONSE}" | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d.get("result",{}).get("name", ""))')"
  if [[ -z "${NAME}" ]]; then
    echo "Qdrant no devolvió un nombre de snapshot" >&2
    exit 1
  fi
  curl -fsS "http://${QDRANT_ADDR}/collections/${COLLECTION}/snapshots/${NAME}" \
    -o "${DEST}/${NAME}"
else
  echo "BACKEND debe ser qdrant o pgvector" >&2
  exit 2
fi
sha256sum "${DEST}"/* > "${DEST}/SHA256SUMS"
echo "Backup creado en ${DEST} (sin secretos de .env)"
