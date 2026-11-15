# API REST

La especificación interactiva está en `/docs` y el esquema OpenAPI en `/openapi.json`.

## Autenticación

```http
X-API-Key: <API_KEY>         # endpoints de consulta
X-API-Key: <ADMIN_API_KEY>   # endpoints de ingesta (/api/v1/ingest/*)
```

Son dos claves distintas y la de consulta no sirve para la ingesta. Con `API_KEY` definida y
`ADMIN_API_KEY` vacía, los endpoints de ingesta responden `503 ADMIN_API_KEY must be configured`;
en producción (`APP_ENV=production`) las dos son obligatorias y, sin ellas, la API responde 503 en
vez de quedarse abierta. Con las dos variables vacías fuera de producción la autenticación se
desactiva, únicamente apropiado para localhost.

Los cuerpos de más de 1 MiB se rechazan con `413` antes de leerlos y antes de comprobar la clave;
las peticiones de la API son JSON pequeño y ninguna se acerca a ese límite.

## Salud

### `GET /health/live`

No carga modelos ni consulta la base vectorial.

### `GET /health/ready`

Carga el embedder si es necesario, valida el esquema vectorial y devuelve HTTP 503 si
alguna dependencia no está disponible.

## Consulta

### `POST /api/v1/search`

```json
{
  "query": "protección de datos personales",
  "top_k": 8,
  "candidate_k": 30,
  "filters": {
    "source": "boe_consolidated",
    "document_ids": ["BOE-A-2018-16673"],
    "article_number": "6",
    "published_from": "2018-01-01",
    "published_to": "2026-12-31"
  }
}
```

### `POST /api/v1/query`

```json
{
  "query": "¿Qué bases jurídicas reconoce el artículo 6?",
  "top_k": 8,
  "filters": {"document_ids": ["BOE-A-2018-16673"]}
}
```

## Ingesta

Todos devuelven HTTP 202 y un `JobStatus`.

### Día

```json
{
  "date": "2026-06-20",
  "sections": ["Disposiciones generales"],
  "force": false,
  "max_items": 100
}
```

### Rango

```json
{
  "from_date": "2026-06-01",
  "to_date": "2026-06-20",
  "sections": [],
  "force": false,
  "max_items_per_day": 200
}
```

### Consolidado

Por identificadores:

```json
{
  "identifiers": ["BOE-A-1978-31229"],
  "as_of": null,
  "force": false
}
```

Por catálogo:

```json
{
  "from_date": "2026-06-01",
  "to_date": "2026-06-20",
  "query": "protección de datos",
  "limit": 500,
  "force": false
}
```

`query` puede ser texto simple, una expresión avanzada del buscador BOE o el objeto JSON
completo exigido por la API. El cliente convierte el texto simple al sobre oficial y
normaliza todas las fechas de respuesta a ISO.

### Local

```json
{
  "path": "/app/data/inbox",
  "recursive": true,
  "force": false
}
```

### Estado

`GET /api/v1/jobs/{uuid}`.

Un trabajo con algún documento fallido se marca `failed`, pero `result.items` conserva
los éxitos y errores individuales.
