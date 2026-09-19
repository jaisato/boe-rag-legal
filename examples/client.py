#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os

import httpx


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--top-k", type=int, default=8)
    args = parser.parse_args()
    headers = {}
    if api_key := os.getenv("API_KEY"):
        headers["X-API-Key"] = api_key
    response = httpx.post(
        f"{args.url.rstrip('/')}/api/v1/query",
        headers=headers,
        json={"query": args.question, "top_k": args.top_k},
        timeout=240,
    )
    response.raise_for_status()
    print(json.dumps(response.json(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
