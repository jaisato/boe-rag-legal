# Gobierno de datos jurídicos

## Proveniencia mínima

No elimines de los chunks:

- identificador BOE;
- URL de origen;
- fecha de publicación;
- fecha de actualización del consolidado;
- fecha de vigencia de la versión cuando exista;
- marca de texto consolidado informativo;
- atribución BOE.

## Actualización

Una estrategia práctica es:

- sumario diario para nuevas publicaciones;
- catálogo consolidado por `from/to` para actualizaciones;
- reingesta periódica del corpus crítico;
- evaluación automática después de cada reconstrucción;
- revisión humana de regresiones jurídicas.

## Documentos propios

Antes de indexar expedientes, contratos o resoluciones internas:

- identifica base jurídica y finalidad;
- aplica minimización y control de acceso;
- define retención y borrado;
- registra origen y versión;
- evita mezclar corpus con distintos niveles de confidencialidad en una misma colección;
- evalúa exposición de datos personales en logs, datasets y prompts.

## Datasets

Los ejemplos generados automáticamente deben etiquetarse como sintéticos/extractivos.
No deben presentarse como respuestas jurídicas validadas. Mantén separados:

- train automático;
- evaluación curada;
- test congelado;
- casos de seguridad y abstención.
