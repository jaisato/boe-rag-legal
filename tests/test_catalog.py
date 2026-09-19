from boe_rag.parsers.catalog import catalog_total, parse_catalog_items


def test_catalog_envelope_is_parsed_recursively() -> None:
    payload = {
        "status": {"code": "200"},
        "data": {
            "total": 2,
            "lista": [
                {"identificador": "BOE-A-2020-1", "titulo": "Uno"},
                {"identificador": "BOE-A-2020-2", "titulo": "Dos"},
            ],
        },
    }
    assert [item["identificador"] for item in parse_catalog_items(payload)] == [
        "BOE-A-2020-1",
        "BOE-A-2020-2",
    ]
    assert catalog_total(payload) == 2
