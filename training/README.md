# HorizonKV Local Agent Training

The desktop app combines a compact built-in HorizonKV guide with local file
retrieval. The guide and retrieval instructions improve grounding immediately;
optional CPU-only LoRA tuning teaches the same answer format to the bundled
Qwen2.5-1.5B-Instruct model.

The starter set is `horizonkv_agent_sft.jsonl`. Each JSONL row contains a
question, the evidence passages to ground it in, and an answer that cites those
passages. Add reviewed examples before relying on a tuned model for broader
coverage. The training prompt formatter is shared with runtime answer
generation so the data and app use the same format.

Install the project's normal dependencies, make the base model available
locally, then run on a high-memory CPU host:

```powershell
python scripts/train_horizonkv_agent_lora.py `
  --model Qwen/Qwen2.5-1.5B-Instruct `
  --data training/horizonkv_agent_sft.jsonl `
  --output runs/horizonkv-agent-1.5b `
  --steps 100 `
  --cpu-threads 4
```

By default the trainer does not download model files. Add `--allow-download`
only when downloading the public base model is intended. Training always uses
the CPU; it applies LoRA to the query and value projections, evaluates held-out
examples, merges the adapter into a standard Transformers model, and writes
`training_metrics.json`. The output directory must be empty or absent.

The tuning script has not been run in this low-memory session. The installer
bundles the base model and retrieval guide until a tuned model has been trained
and explicitly selected for packaging.
