#!/usr/bin/env bash
set -euo pipefail
if [[ -n "${BASE_URL:-}" ]]; then
  TARGET_URL="${BASE_URL%/}"
else
  API_ADDR="$(docker compose port api 8000 | head -n 1)"
  if [[ -z "${API_ADDR}" ]]; then
    echo "No se pudo determinar el puerto publicado de la API" >&2
    exit 1
  fi
  TARGET_URL="http://${API_ADDR}"
fi
HEADER=()
KEY="${API_KEY:-}"
if [[ -z "${KEY}" ]]; then
  KEY="$(docker compose exec -T api sh -lc 'printf "%s" "${API_KEY:-}"' 2>/dev/null || true)"
fi
if [[ -n "${KEY}" ]]; then HEADER=(-H "X-API-Key: ${KEY}"); fi

python3 scripts/wait_for_service.py "${TARGET_URL}/health/live" --timeout 120
curl -fsS "${TARGET_URL}/health/live" | python3 -m json.tool
curl -fsS "${HEADER[@]}" "${TARGET_URL}/health/ready" | python3 -m json.tool
curl -fsS "${HEADER[@]}" "${TARGET_URL}/api/v1/stats" | python3 -m json.tool

echo "Smoke test OK"
