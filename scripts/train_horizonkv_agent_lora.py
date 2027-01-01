#!/usr/bin/env python3
"""CPU-only supervised LoRA tuning for the HorizonKV local agent."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from horizonkv.agent_knowledge import (
    AGENT_SYSTEM_PROMPT,
    format_grounded_user_prompt,
)

_DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
_TARGETS = ("q_proj", "v_proj")


def load_examples(path: Path) -> list[dict[str, Any]]:
    """Load and validate grounded question/reference/answer rows."""
    examples = []
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON.") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: each row must be an object.")
            question = row.get("question")
            answer = row.get("answer")
            references = row.get("references")
            if not isinstance(question, str) or not question.strip():
                raise ValueError(f"{path}:{line_number}: question must be non-empty text.")
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError(f"{path}:{line_number}: answer must be non-empty text.")
            if (
                not isinstance(references, list)
                or not references
                or any(not isinstance(value, str) or not value.strip() for value in references)
            ):
                raise ValueError(
                    f"{path}:{line_number}: references must be a non-empty list of text."
                )
            format_grounded_user_prompt(question, references)
            examples.append(
                {
                    "question": question.strip(),
                    "references": references,
                    "answer": answer.strip(),
                }
            )
    if len(examples) < 4:
        raise ValueError("At least four examples are required for a train/validation split.")
    return examples


def _encode_example(tokenizer, example: dict[str, Any], max_seq_len: int):
    user_prompt = format_grounded_user_prompt(
        example["question"], example["references"]
    )
    prompt_messages = [
        {"role": "system", "content": AGENT_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    full_messages = prompt_messages + [
        {"role": "assistant", "content": example["answer"]}
    ]
    prompt_ids = list(
        tokenizer.apply_chat_template(
            prompt_messages, tokenize=True, add_generation_prompt=True
        )
    )
    full_ids = list(
        tokenizer.apply_chat_template(
            full_messages, tokenize=True, add_generation_prompt=False
        )
    )
    if full_ids[: len(prompt_ids)] != prompt_ids:
        raise ValueError("Tokenizer chat template does not preserve the prompt prefix.")
    if len(full_ids) > max_seq_len:
        raise ValueError(
            f"Training example exceeds max_seq_len={max_seq_len}; increase the limit "
            "or shorten the example rather than truncating its answer."
        )
    if len(full_ids) <= len(prompt_ids):
        raise ValueError("Training example has no assistant target tokens.")
    return prompt_ids, full_ids


def train(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from palimpsest.operators.lora import attach_lora, merge_lora

    examples = load_examples(args.data)
    if args.steps < 1 or args.rank < 1 or args.max_seq_len < 8 or args.cpu_threads < 1:
        raise ValueError("steps, rank, cpu_threads, and max_seq_len must be positive.")
    if args.learning_rate <= 0.0 or args.alpha <= 0.0:
        raise ValueError("learning_rate and alpha must be positive.")
    output_dir = args.output.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(f"Output directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    torch.set_num_threads(args.cpu_threads)
    local_files_only = not args.allow_download
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, local_files_only=local_files_only, trust_remote_code=False
    )
    if not callable(getattr(tokenizer, "apply_chat_template", None)):
        raise ValueError("The selected tokenizer must provide a chat template.")
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float32,
        use_safetensors=True,
        local_files_only=local_files_only,
        trust_remote_code=False,
    ).to("cpu")
    model.config.use_cache = False
    model.requires_grad_(False)

    targets = tuple(args.targets.split(","))
    if not targets or any(not target.strip() for target in targets):
        raise ValueError("--targets must be a comma-separated list of linear layer names.")
    targets = tuple(target.strip() for target in targets)
    trainable = attach_lora(
        model,
        r=args.rank,
        alpha=args.alpha,
        targets=targets,
        unfreeze_norms=False,
    )
    if not trainable:
        raise ValueError(
            f"No LoRA target layers were found for {targets!r}; model must expose "
            "Qwen-style decoder projections."
        )
    trainable_parameter_count = sum(parameter.numel() for parameter in trainable)

    encoded = [_encode_example(tokenizer, row, args.max_seq_len) for row in examples]
    order = list(range(len(encoded)))
    random.Random(args.seed).shuffle(order)
    validation_count = max(1, len(order) // 5)
    validation_ids = order[:validation_count]
    training_ids = order[validation_count:]
    if not training_ids:
        raise ValueError("The dataset split produced no training examples.")

    def tensors(example_index: int):
        prompt_ids, full_ids = encoded[example_index]
        input_ids = torch.tensor([full_ids], dtype=torch.long, device="cpu")
        labels = input_ids.clone()
        labels[:, : len(prompt_ids)] = -100
        return input_ids, labels

    def validation_loss() -> float:
        model.eval()
        total = 0.0
        with torch.inference_mode():
            for example_index in validation_ids:
                input_ids, labels = tensors(example_index)
                total += float(
                    model(input_ids=input_ids, labels=labels, use_cache=False).loss
                )
        model.train()
        return total / len(validation_ids)

    initial_validation_loss = validation_loss()
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate)
    started = time.perf_counter()
    last_training_loss = 0.0
    model.train()
    for step in range(args.steps):
        if step and step % len(training_ids) == 0:
            random.Random(args.seed + step).shuffle(training_ids)
        example_index = training_ids[step % len(training_ids)]
        input_ids, labels = tensors(example_index)
        optimizer.zero_grad(set_to_none=True)
        loss = model(input_ids=input_ids, labels=labels, use_cache=False).loss
        if not bool(torch.isfinite(loss)):
            raise RuntimeError(f"Training loss became non-finite at step {step + 1}.")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        last_training_loss = float(loss.detach())
        if (step + 1) % max(1, args.steps // 10) == 0 or step + 1 == args.steps:
            print(
                f"step {step + 1}/{args.steps}: loss={last_training_loss:.5f}",
                flush=True,
            )

    final_validation_loss = validation_loss()
    del optimizer
    merged_layers = merge_lora(model, targets=targets)
    if merged_layers == 0:
        raise RuntimeError("LoRA training completed without merging any adapted layers.")
    del trainable
    model.config.use_cache = True
    model.to(dtype=torch.float16)
    model.save_pretrained(
        output_dir, safe_serialization=True, max_shard_size="2GB"
    )
    tokenizer.save_pretrained(output_dir)
    report = {
        "model": args.model,
        "device": "cpu",
        "dataset": str(args.data),
        "dataset_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
        "examples": len(examples),
        "training_examples": len(training_ids),
        "validation_examples": len(validation_ids),
        "steps": args.steps,
        "rank": args.rank,
        "alpha": args.alpha,
        "targets": list(targets),
        "trainable_parameters": trainable_parameter_count,
        "merged_layers": merged_layers,
        "output_dtype": "float16",
        "initial_validation_loss": initial_validation_loss,
        "final_training_loss": last_training_loss,
        "final_validation_loss": final_validation_loss,
        "elapsed_seconds": time.perf_counter() - started,
        "output": str(output_dir),
    }
    (output_dir / "training_metrics.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=_DEFAULT_MODEL)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("training/horizonkv_agent_sft.jsonl"),
    )
    parser.add_argument("--output", type=Path, default=Path("runs/horizonkv-agent-1.5b"))
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--alpha", type=float, default=16.0)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--max-seq-len", type=int, default=512)
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--targets", default="q_proj,v_proj")
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="Allow downloading the base model; otherwise use only the local cache.",
    )
    args = parser.parse_args()
    print(json.dumps(train(args), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
