# Política de seguridad

No publiques vulnerabilidades con datos sensibles en un issue público. Comunícalas al
responsable del despliegue o mantenedor del repositorio.

## Alcance

Revisa especialmente:

- SSRF y rutas de ingesta;
- autenticación de API y bases;
- exposición de documentos locales;
- dependencias/modelos de terceros;
- restauración de snapshots;
- prompt injection contenida en documentos;
- fuga de secretos a logs o datasets.

## Configuración mínima recomendada

- API detrás de TLS.
- `API_KEY` y `ADMIN_API_KEY` distintas.
- Qdrant/PostgreSQL/Ollama sin puertos públicos.
- credenciales mediante secretos.
- imágenes fijadas por digest.
- usuario no root (ya aplicado en la API).
- copia de seguridad cifrada y probada.
- revisión de licencias/model cards antes de descargar modelos.
