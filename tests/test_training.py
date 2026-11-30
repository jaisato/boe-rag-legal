"""Preparación de datos de training.py con la librería `datasets` instalada (extra `ml`).

Los modelos son falsos: lo que se comprueba es el uso de `datasets`
(`Dataset.from_dict` y `map(batched=True, remove_columns=...)`), que es lo que
cambia entre versiones mayores de la librería. Sin el extra `ml` (CI con `.[dev]`)
se omiten; corren en la imagen `test` del Dockerfile, que instala `.[all]`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("datasets")

from boe_rag.training import train_generator, train_retriever  # noqa: E402


class _Recorder:
    """Guarda lo que recibe el trainer falso."""

    def __init__(self) -> None:
        self.train_dataset: Any = None
        self.trained = False


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def test_train_retriever_builds_anchor_positive_dataset(tmp_path, monkeypatch):
    recorder = _Recorder()

    class FakeModel:
        def __init__(self, name: str) -> None:
            self.name = name

        def save_pretrained(self, path: str) -> None:
            Path(path).mkdir(parents=True, exist_ok=True)

    class FakeTrainer:
        def __init__(self, *, model, args, train_dataset, loss) -> None:
            recorder.train_dataset = train_dataset

        def train(self) -> None:
            recorder.trained = True

    fake = SimpleNamespace(
        SentenceTransformer=FakeModel,
        SentenceTransformerTrainer=FakeTrainer,
        SentenceTransformerTrainingArguments=lambda **kwargs: SimpleNamespace(**kwargs),
        losses=SimpleNamespace(MultipleNegativesRankingLoss=lambda model: ("mnrl", model)),
    )
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake)
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    _write_jsonl(
        dataset_dir / "retrieval_train.jsonl",
        [
            {"anchor": "¿Qué establece el artículo 14?", "positive": "Los españoles son iguales."},
            {"anchor": "¿Qué dispone el artículo 1?", "positive": "España se constituye."},
        ],
    )

    manifest = train_retriever(dataset_dir, tmp_path / "out", base_model="base", epochs=1.0)

    assert recorder.trained
    assert recorder.train_dataset.column_names == ["anchor", "positive"]
    assert recorder.train_dataset["positive"] == ["Los españoles son iguales.", "España se constituye."]
    assert manifest["examples"] == 2
    assert (tmp_path / "out" / "training_manifest.json").exists()


def test_train_generator_tokenizes_chat_rows_without_text_column(tmp_path, monkeypatch):
    recorder = _Recorder()

    class FakeTokenizer:
        pad_token_id = 0
        eos_token_id = 1

        @classmethod
        def from_pretrained(cls, *_args, **_kwargs):
            return cls()

        def apply_chat_template(self, messages, tokenize, add_generation_prompt):
            return "\n".join(f"{m['role']}: {m['content']}" for m in messages)

        def __call__(self, texts, truncation, max_length, padding):
            ids = [[len(word) for word in text.split()][:max_length] for text in texts]
            return {"input_ids": ids, "attention_mask": [[1] * len(row) for row in ids]}

        def __len__(self) -> int:
            return 32

        def save_pretrained(self, path: str) -> None:
            Path(path).mkdir(parents=True, exist_ok=True)

    class FakeModel:
        config = SimpleNamespace(use_cache=True)

        @classmethod
        def from_pretrained(cls, *_args, **_kwargs):
            return cls()

        def get_input_embeddings(self):
            return SimpleNamespace(num_embeddings=32)

    class FakeTrainer:
        def __init__(self, *, model, args, train_dataset, data_collator) -> None:
            recorder.train_dataset = train_dataset

        def train(self) -> None:
            recorder.trained = True

        def save_model(self, path: str) -> None:
            Path(path).mkdir(parents=True, exist_ok=True)

    fake = SimpleNamespace(
        AutoTokenizer=FakeTokenizer,
        AutoModelForCausalLM=FakeModel,
        DataCollatorForLanguageModeling=lambda **kwargs: SimpleNamespace(**kwargs),
        Trainer=FakeTrainer,
        TrainingArguments=lambda **kwargs: SimpleNamespace(**kwargs),
        # datasets lo consulta al calcular la huella de la función de map() si
        # "transformers" está importado; una clase aparte: el tokenizador falso
        # no debe recibir el tratamiento especial de los tokenizadores reales.
        PreTrainedTokenizerBase=type("PreTrainedTokenizerBase", (), {}),
    )
    monkeypatch.setitem(sys.modules, "transformers", fake)
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    messages = [
        {"role": "system", "content": "Responde con el contexto."},
        {"role": "user", "content": "Contexto: art. 14. Pregunta: ¿igualdad?"},
        {"role": "assistant", "content": "Todos son iguales [1]."},
    ]
    _write_jsonl(dataset_dir / "rag_sft_train.jsonl", [{"messages": messages}] * 3)

    manifest = train_generator(
        dataset_dir, tmp_path / "out", base_model="base", use_lora=False, max_length=256
    )

    assert recorder.trained
    assert recorder.train_dataset.num_rows == 3
    assert "text" not in recorder.train_dataset.column_names
    assert {"input_ids", "attention_mask"} <= set(recorder.train_dataset.column_names)
    assert manifest["examples"] == 3
