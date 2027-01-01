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
  --rank 4 `
  --max-seq-len 512 `
  --cpu-threads 1
```

By default the trainer does not download model files. Add `--allow-download`
only when downloading the public base model is intended. Training always uses
the CPU; it applies rank-4 LoRA to the query and value projections, evaluates
held-out examples, merges the adapter into a standard Transformers model, and
writes `training_metrics.json`. The shorter sequence limit and lower rank reduce
training work and adapter state at the cost of adaptation capacity. The output
directory must be empty or absent.

The desktop app bounds prompts to 512 question characters and three evidence
passages of at most 320 characters each. It caps model context at 512 tokens,
planner output at 16 tokens, and answer output at 96 tokens to reduce per-query
prefill, KV-cache, and generation work. These limits can omit details from long
questions or passages; add focused source files and ask a narrower question
when evidence is incomplete.

The optional Windows model benchmark reports its process peak RSS alongside
latency. This includes Python and retrieval overhead as well as model memory;
it is not a measurement of model weights in isolation.

The tuning script has not been run in this low-memory session. The installer
bundles the base model and retrieval guide until a tuned model has been trained
and explicitly selected for packaging.
