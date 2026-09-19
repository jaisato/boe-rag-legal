from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from boe_rag.utils import json_dump


def train_retriever(
    dataset_dir: Path,
    output_dir: Path,
    *,
    base_model: str = "BAAI/bge-m3",
    epochs: float = 1.0,
    batch_size: int = 8,
    learning_rate: float = 2e-5,
    warmup_ratio: float = 0.1,
    fp16: bool = False,
    bf16: bool = False,
) -> dict[str, Any]:
    """Fine-tune a bi-encoder using Sentence Transformers MultipleNegativesRankingLoss."""
    try:
        from datasets import Dataset
        from sentence_transformers import (
            SentenceTransformer,
            SentenceTransformerTrainer,
            SentenceTransformerTrainingArguments,
            losses,
        )
    except ImportError as exc:
        raise RuntimeError(
            "Training dependencies are missing. Install `.[ml]` or use the Docker image."
        ) from exc

    train_path = dataset_dir / "retrieval_train.jsonl"
    if not train_path.exists():
        raise FileNotFoundError(train_path)
    rows = [
        json.loads(line)
        for line in train_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError("retrieval_train.jsonl is empty")
    dataset = Dataset.from_dict(
        {
            "anchor": [row["anchor"] for row in rows],
            "positive": [row["positive"] for row in rows],
        }
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    model = SentenceTransformer(base_model)
    loss = losses.MultipleNegativesRankingLoss(model)
    arguments = SentenceTransformerTrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        learning_rate=learning_rate,
        warmup_ratio=warmup_ratio,
        fp16=fp16,
        bf16=bf16,
        save_strategy="epoch",
        logging_steps=max(1, min(25, len(rows) // max(1, batch_size))),
        report_to="none",
    )
    trainer = SentenceTransformerTrainer(
        model=model,
        args=arguments,
        train_dataset=dataset,
        loss=loss,
    )
    trainer.train()
    model.save_pretrained(str(output_dir / "final"))
    manifest = {
        "created_at": datetime.now(UTC).isoformat(),
        "base_model": base_model,
        "examples": len(rows),
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "warmup_ratio": warmup_ratio,
        "fp16": fp16,
        "bf16": bf16,
        "model_path": str(output_dir / "final"),
    }
    json_dump(output_dir / "training_manifest.json", manifest)
    return manifest


def train_generator(
    dataset_dir: Path,
    output_dir: Path,
    *,
    base_model: str,
    epochs: float = 1.0,
    batch_size: int = 1,
    gradient_accumulation_steps: int = 8,
    learning_rate: float = 2e-5,
    max_length: int = 2048,
    use_lora: bool = True,
    lora_r: int = 16,
    fp16: bool = False,
    bf16: bool = False,
) -> dict[str, Any]:
    """Fine-tune a causal language model on the generated legal RAG SFT dataset.

    The default LoRA route is suitable for local experimentation. Hardware and
    licensing requirements still depend on the selected base model.
    """
    try:
        from datasets import Dataset
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            DataCollatorForLanguageModeling,
            Trainer,
            TrainingArguments,
        )
    except ImportError as exc:
        raise RuntimeError(
            "Generator training dependencies are missing. Install `.[ml]` or use the Docker image."
        ) from exc

    train_path = dataset_dir / "rag_sft_train.jsonl"
    if not train_path.exists():
        raise FileNotFoundError(train_path)
    rows = [
        json.loads(line)
        for line in train_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError("rag_sft_train.jsonl is empty")

    tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            tokenizer.add_special_tokens({"pad_token": "<|pad|>"})
        else:
            tokenizer.pad_token = tokenizer.eos_token

    def render(messages: list[dict[str, str]]) -> str:
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )
        except (ValueError, AttributeError):
            return "\n\n".join(
                f"{message['role'].upper()}: {message['content']}" for message in messages
            )

    dataset = Dataset.from_dict({"text": [render(row["messages"]) for row in rows]})

    def tokenize(batch: dict[str, list[str]]) -> dict[str, Any]:
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_length,
            padding=False,
        )

    tokenized = dataset.map(tokenize, batched=True, remove_columns=["text"])
    model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype="auto")
    if model.get_input_embeddings().num_embeddings != len(tokenizer):
        model.resize_token_embeddings(len(tokenizer))
    if use_lora:
        try:
            from peft import LoraConfig, get_peft_model
        except ImportError as exc:
            raise RuntimeError("LoRA training requires the `peft` package.") from exc
        model = get_peft_model(
            model,
            LoraConfig(
                r=lora_r,
                lora_alpha=lora_r * 2,
                lora_dropout=0.05,
                bias="none",
                task_type="CAUSAL_LM",
                target_modules="all-linear",
            ),
        )
    model.config.use_cache = False
    output_dir.mkdir(parents=True, exist_ok=True)
    args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        fp16=fp16,
        bf16=bf16,
        gradient_checkpointing=True,
        save_strategy="epoch",
        logging_steps=max(1, min(25, len(rows))),
        report_to="none",
        remove_unused_columns=False,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tokenized,
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
    )
    trainer.train()
    final_path = output_dir / "final"
    trainer.save_model(str(final_path))
    tokenizer.save_pretrained(str(final_path))
    manifest = {
        "created_at": datetime.now(UTC).isoformat(),
        "base_model": base_model,
        "examples": len(rows),
        "epochs": epochs,
        "batch_size": batch_size,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "learning_rate": learning_rate,
        "max_length": max_length,
        "use_lora": use_lora,
        "lora_r": lora_r if use_lora else None,
        "fp16": fp16,
        "bf16": bf16,
        "model_path": str(final_path),
    }
    json_dump(output_dir / "generator_training_manifest.json", manifest)
    return manifest
