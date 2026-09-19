from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from boe_rag.rag import RAGService
from boe_rag.utils import json_dump


def evaluate_retrieval(
    rag: RAGService,
    evaluation_file: Path,
    *,
    k_values: tuple[int, ...] = (1, 3, 5, 10),
    output_path: Path | None = None,
    max_examples: int | None = None,
) -> dict[str, Any]:
    rows = [
        json.loads(line)
        for line in evaluation_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if max_examples is not None:
        rows = rows[:max_examples]
    if not rows:
        raise ValueError("Evaluation file is empty")
    max_k = max(k_values)
    recall_hits = {k: 0 for k in k_values}
    reciprocal_ranks: list[float] = []
    ndcg_values: list[float] = []
    details: list[dict[str, Any]] = []
    for row in rows:
        relevant = set(row["relevant_chunk_ids"])
        hits = rag.search(row["query"], top_k=max_k, candidate_k=max(max_k * 3, 30))
        retrieved = [hit.chunk.id for hit in hits]
        for k in k_values:
            if relevant.intersection(retrieved[:k]):
                recall_hits[k] += 1
        rank = next((index for index, item in enumerate(retrieved, start=1) if item in relevant), None)
        reciprocal_ranks.append(1.0 / rank if rank else 0.0)
        dcg = sum(1.0 / math.log2(index + 1) for index, item in enumerate(retrieved, start=1) if item in relevant)
        ideal_count = min(len(relevant), max_k)
        idcg = sum(1.0 / math.log2(index + 1) for index in range(1, ideal_count + 1))
        ndcg_values.append(dcg / idcg if idcg else 0.0)
        details.append(
            {
                "id": row.get("id"),
                "query": row["query"],
                "relevant": sorted(relevant),
                "retrieved": retrieved,
                "first_relevant_rank": rank,
            }
        )
    metrics = {
        "created_at": datetime.now(UTC).isoformat(),
        "evaluation_file": str(evaluation_file),
        "examples": len(rows),
        "recall": {f"@{k}": recall_hits[k] / len(rows) for k in k_values},
        "mrr": sum(reciprocal_ranks) / len(rows),
        f"ndcg@{max_k}": sum(ndcg_values) / len(rows),
        "details": details,
    }
    if output_path:
        json_dump(output_path, metrics)
    return metrics
