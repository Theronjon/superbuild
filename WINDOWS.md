# Running HorizonKV on Windows

This guide documents what works, what does not, and how to verify HorizonKV on
Windows 11. It is based on a full test-suite and benchmark run on
**Windows 11, Python 3.13, torch 2.11.0+cu128, NVIDIA RTX 5070 (12 GB)**.

The PyTorch/CUDA MLA backend in
[`horizonkv/torch_mla.py`](horizonkv/torch_mla.py) with persistent NVMe `L4`
cold storage (including Level-2 `.mla.sbox` Super-Boxes in `v0.4.0+`) works on
Windows after the portability fixes from PR #15 / PR #17. The Apple Silicon MLX
path (`horizonkv.attach`, `hkv` CLI attach flow) does not apply on Windows; see
[Limitations](#limitations) below.

## What works

| Component | Status on Windows | Verified |
|---|---|---|
| `horizonkv.torch_mla` (PyTorch/CUDA MLA backend) | Works, including NVMe L4 layout, `.mla.sbox` Super-Boxes, async prefetch, and session save/resume | Yes (full test suite) |
| `scripts/bench_cuda_mla.py --device cuda` | Works on NVIDIA GPUs | Yes: RTX 5070 receipt at [`reports/win_rtx5070_mla_receipt.json`](reports/win_rtx5070_mla_receipt.json) |
| `horizonkv.flash_decode_cuda` (native CUDA Split-K FlashDecode) | Works on NVIDIA GPUs with MSVC + `ninja` + CUDA toolkit | Yes (`v0.8.0`: `16/16` tests on RTX 5070 / `sm_120`, `21.4×` speedup at `16K`, Issue #42) |
| `palimpsest.mlx_x0.l4_archive` (`.mbox` disk archive) | Works in pure NumPy without MLX (`v0.8.1+`) | Yes (guarded `fcntl`/`resource`/`mlx`, `O_BINARY`, thread-safe Windows positional I/O) |
| `scripts/verify_receipts.py` | Works | Yes |
| Test suite (`pytest tests/`) | Passes with MLX-only modules skipping cleanly | Yes (`v0.8.0` on RTX 5070: `198 passed, 56 skipped, 0 failed`, Issue #42) |

## Installation

Python 3.10+ is required (`requires-python = ">=3.10"` in `pyproject.toml`).
The `mlx` and `mlx-lm` dependencies are gated to
`sys_platform == 'darwin' and platform_machine == 'arm64'`, so a plain
install on Windows skips them automatically:

```powershell
git clone https://github.com/ashhart/HKV.git
cd HKV
python -m pip install -e .
```

For the PyTorch/CUDA MLA backend, install a CUDA-enabled torch build. On
Windows, use the official PyTorch index for your CUDA version (`cu128` works on
RTX 50-series / Blackwell):

```powershell
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
```

Optional extras:

```powershell
python -m pip install -e ".[dev]"      # pytest + cryptography
python -m pip install -e ".[cuda]"     # torch + ninja (ninja is required to build the native CUDA extension)
```

Note: the `hkv` CLI's `attach()` entry point targets Apple Silicon MLX and is
not usable on Windows; the CLI itself imports and runs, while MLX execution
requires Apple Silicon. `hkv run` / `hkv chat` detect the missing MLX backend
and print a pointer to the PyTorch/CUDA path instead of crashing.

## Running the tests

```powershell
python -m pytest tests/ -q
```

All MLX-only test modules skip cleanly on Windows via `pytest.importorskip
("mlx")`, so no `--ignore` flags are needed. `tests/test_vllm_connector.py` runs
on Windows (2 tests skip via `@pytest.mark.skipif`, see below).
`tests/test_direct_io.py` runs on Windows too (`DirectIOFile` has a Windows
binary-I/O emulation; see PR #44).

For native CUDA FlashDecode kernel tests (`tests/test_flash_decode_cuda.py`),
install `ninja` (`pip install ninja`) and launch from an MSVC developer prompt
(`vcvars64.bat`). If an interrupted compile leaves a stale
`torch_extensions/.../lock` file, remove that lock file before retrying so
`cpp_extension.load` does not block waiting on it.

### Resolved Windows platform gaps (merged in `v0.4.1`)

The initial Windows 11 test run on `v0.3.0` (`70 passed, 2 failed, 5 skipped`
in ~20 s) surfaced two cross-platform failures, both now fixed in `v0.4.1`:

1. **`tests/test_qbox.py::test_qbox_torch_numpy_parity`** (fixed via PR #7):
   float32 BLAS reduction order on x86_64 Windows differs from NumPy by up to
   `~2.4e-4` absolute on values around `~1e3` (`~2.4e-7` relative). Fixed with
   `rtol=1e-5, atol=1e-4`; float64 parity remains `< 1e-11`.

2. **`tests/test_crypto.py::test_cli_sitehook_attach_and_engine_fail_closed_security`**
   (fixed via PR #16): `sitecustomize.py` now validates `HKV_L4_KEY_ENV` before
   importing `horizonkv.attach` (which imports `mlx`), so fail-closed key
   validation works on Linux and Windows without `mlx`.

### Resolved Windows platform gaps (vLLM KV connector, PR #23 / v0.5.2)

`horizonkv/vllm_connector.py` previously crashed at import time on Windows
(`import fcntl` -> `ModuleNotFoundError`), making the whole vLLM KV-connector
path unusable there. Fixed in PR #23 and hardened in `v0.5.2`:

1. **POSIX-only `import fcntl` gated** behind `try/except` so the module
   imports on Windows.
2. **Cross-platform `_flock()` helper**: POSIX keeps `fcntl.flock()`; Windows
   maps `LOCK_EX`/`LOCK_NB`/`LOCK_UN` onto `msvcrt.locking()` with byte-0
   seek and bounded retry/backoff on blocking lock contention (Issue #25).
3. **Reader-pin refcount fix**: `msvcrt` has no shared-lock mode, so on Windows
   `_acquire_reader_pin` relies on the in-process refcount alone (NVMe session
   directories are single-process on Windows). Previously the shared-lock
   acquisition silently failed yet still incremented the refcount, desyncing
   pin state.
4. **Deferred cleanup for evict-while-open directories**: Windows cannot unlink
   directories containing open files, so evicted directories with live handles
   reap automatically on FD close via a `torch_mla._close_tracked` hook plus
   an `atexit` backstop.

Two `test_vllm_connector.py` tests (`test_15`, `test_22`) skip on Windows via
`@pytest.mark.skipif`: they simulate cross-process shared locks via `fcntl` or
POSIX open-file directory unlink semantics. The remaining 24 tests pass on
Windows 11, and `tests/test_verify_receipts.py` avoids Windows symlink teardown
races by staging isolated copies instead of repo symlinks.

### Resolved Windows platform gaps (v0.6.0 / v0.7.0 modules, PR #36 / #39 / #40)

A full v0.7.0 suite run on Windows 11 surfaced three more Windows-only defects
in the newer modules, all now fixed:

1. **`horizonkv/wht_quant.py`: `HorizonWHTColdArchive` binary I/O (PR #36).**
   The cold block store used bare `os.pwrite` / `os.pread` (which do not exist
   on Windows) and opened the block file without `O_BINARY`, so `os.read` /
   `os.write` ran in text mode and truncated binary records at the first `0x1a`
   byte (a 1088-byte quantized block read back as 276 bytes). Fixed with
   `_pwrite_at` / `_pread_at` helpers that reopen an independent handle per call
   (same strategy as `torch_mla`, never `os.dup` + `os.lseek`) and carry
   `O_BINARY`.

2. **`horizonkv/radix.py`: atomic-write text-mode corruption (PR #40).**
   `_atomic_write_bytes` opened the temp file without `O_BINARY`, so every
   `0x0a` byte in an encrypted `.hkvnode` payload was translated to `0x0d 0x0a`
   on disk, silently growing the record and failing the next read's
   record-length check (`Corrupt .hkvnode record: record length mismatch`).
   The sibling helper in `gqa_cache.py` already used binary-safe `open(tmp,
   "wb")`; `radix.py` was the odd one out. Fixed by adding `O_BINARY` to the
   atomic-write and `_FileLock` fds.

3. **`tests/test_flash_decode_cuda.py`: GPU parity tests failed without a
   toolchain (PR #39).** The library falls back to the PyTorch reference when
   the native extension cannot compile, but the 7 native GPU parity tests
   asserted on the native path and failed instead of skipping. They now skip
   with a reason naming the missing toolchain (Ninja + host C++ compiler +
   CUDA/HIP toolkit); set `HKV_REQUIRE_NATIVE_FLASH_DECODE=1` to keep the old
   hard-failure behavior for CI that must guarantee the native path.

### Verified `v0.8.0` Blackwell CUDA & `v0.8.1` `.mbox` portability (Issue #42)

Independent Windows 11 verification on `v0.8.0` (RTX 5070 12 GB, `sm_120`,
`torch 2.11.0+cu128`, `nvcc 12.9`, VS 2022 Build Tools + `ninja`, Issue #42)
passed `198 passed, 56 skipped, 0 failed`, including all `16/16` native CUDA
FlashDecode tests (standard and fused `value_residual` paths, `21.4×` speedup
over PyTorch at `16K`).

In `v0.8.1`, [`palimpsest/mlx_x0/l4_archive.py`](palimpsest/mlx_x0/l4_archive.py)
and [`horizonkv/_gen_gc.py`](horizonkv/_gen_gc.py) also drop their hard POSIX
and MLX import requirements: `fcntl`, `resource`, and `mlx.core` are guarded
with `try/except ImportError`, every `_L4FDPool` open carries `O_BINARY`, and
`_pwrite_all`/`_pread_all` use thread-safe Windows handle caching and
independent-handle reads (cleaned on pool eviction and `retire()`), enabling
disk-streamed `.mbox` tests directly on Windows.

**Rule of thumb for future contributors:** any `os.open` / `open` that touches
KV or archive bytes must carry `O_BINARY` on Windows, and any positional I/O
must not assume `os.pread` / `os.pwrite` exist. The two failure modes are
silent on write and only surface on read, often as a length or checksum
mismatch far from the actual bug.

## Running the CUDA benchmark

```powershell
python scripts/bench_cuda_mla.py --device cuda --tokens 610000 --layers 60 `
  --out reports/win_rtx5070_mla_receipt.json
```

Reference run on RTX 5070 (12 GB), Windows 11, torch `2.11.0+cu128` (`v0.3.0`
flat `.mla.box` baseline), headline numbers from
[`reports/win_rtx5070_mla_receipt.json`](reports/win_rtx5070_mla_receipt.json):

- Prefill + NVMe stream: `252.58 s` (`2,415.1 tok/s`)
- Dense fp16 Full KV `40,209.96 MiB` vs HorizonKV GPU KV `50.228 MiB` (`800.56×`)
- Permanent Host RAM: `0 B`; NVMe disk: `22,886.24 MiB`
- Cold session open: `117.89 ms`; first query: `14,021.40 ms`; mean query: `6,853.23 ms`
- Planted-needle recall: `480/480` (`100.0%`), cross-block span `480/480` (`100.0%`)

As with the CPU receipt, this is a synthetic absorbed-MLA lookup
microbenchmark (zero Transformer layer compute); it validates indexing,
storage layout, cold open, and retrieval plumbing on real NVIDIA hardware,
not end-to-end LLM accuracy or serving latency. On `v0.4.0+`, `--sbox-size 8`
is enabled by default to cut cold `.mla.box` scan I/O.

## Running the local LLM retrieval-agent benchmark

The confidence-gated retrieval agent can use a local causal Hugging Face model
for both embeddings and query refinement, without loading separate embedding
and generation models. The library is local-only by default. To explicitly
download the public Qwen2.5-1.5B-Instruct model and run the Windows CPU
comparison:

```powershell
python -m pip install numpy transformers
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python scripts/bench_local_llm_agent.py `
  --model Qwen/Qwen2.5-1.5B-Instruct `
  --download-model `
  --repetitions 3 `
  --output agent-benchmark.json
```

The benchmark verifies that a confident retrieval does not call the LLM,
compares its median latency against a forced one-call refinement control, and
checks that the top result is unchanged. For a repeatable GitHub-hosted Windows
run, manually dispatch [`.github/workflows/ci.yml`](.github/workflows/ci.yml)
with `run_local_llm_agent_benchmark=true`; the JSON report is uploaded as a
workflow artifact. Results are hardware- and model-specific and must not be
generalized to ambiguous queries that do invoke the LLM.
The benchmark uses the real local LLM for query embedding and refinement, with
orthogonal synthetic distractors to keep the confidence-gate comparison
repeatable; it is a retrieval latency test, not an end-to-end answer-quality
benchmark.

## Fine-tuning the local agent (CPU only)

The local agent starts with the built-in HorizonKV retrieval guide and grounded
answer instructions. For an optional supervised LoRA tune of
Qwen2.5-1.5B-Instruct, prepare reviewed examples in
[`training/horizonkv_agent_sft.jsonl`](training/horizonkv_agent_sft.jsonl) and
follow [`training/README.md`](training/README.md). The trainer is CPU-only and
exports a merged Transformers model plus validation-loss metrics. This session
does not train or bundle custom weights; the Windows installer continues to
contain the base model until a trained model is explicitly selected.

## Running the local agent UI

After installing PyTorch and Transformers as above, launch:

```powershell
python scripts/horizonkv_agent_ui.py
```

The window loads one Hugging Face causal model for query embeddings, bounded
retrieval refinement, and final grounded answers. The default bundled model is
Qwen2.5-1.5B-Instruct, and a compact built-in HorizonKV guide is indexed
automatically so the app can answer project questions before users add files.
Model downloads are off by default; check the download box before loading a
model ID that is not already cached. Add local `.md`, `.py`, `.rst`, `.txt`,
`.json`, `.yaml`, `.yml`, or `.toml` files, then ask a question. The SQLite
retrieval index is stored in `%LOCALAPPDATA%\HorizonKV\agent-ui`; the model,
files, and prompts stay local.

## Building the Windows installer

The Windows CI workflow can create an installable per-user setup program. From
the repository's Actions page, dispatch `.github/workflows/ci.yml` with
`build_windows_installer=true`. After the run succeeds, download the
`horizonkv-local-agent-windows-installer` artifact, extract all of its files
into the same directory, and run `HorizonKV-Local-Agent-Setup.exe`. The setup
executable uses adjacent data parts because the complete offline bundle exceeds
Windows' single-executable size limit. The installer includes the app, Python,
PyTorch and Transformers runtime, and the Qwen2.5-1.5B-Instruct model weights.
It creates Start Menu and optional desktop shortcuts and registers an
uninstaller. The built-in guide supports HorizonKV questions immediately; users
can add their own local documents. The default installation can run offline;
choosing another model may require selecting a local model directory or opting
in to a Hugging Face download.

## Windows-specific implementation notes

The NVMe `L4` path in `horizonkv/torch_mla.py` needed three Windows-specific
fixes (PR #15 / PR #17), documented here so future contributors do not
re-discover them:

1. **POSIX-only imports.** `fcntl` and `resource` are imported conditionally by
   platform; on Windows they are unavailable and must not be imported at module
   load.

2. **`O_BINARY` on every binary open.** Windows `os.open` defaults to text
   mode, which truncates reads and writes at the first `0x1A` (Ctrl-Z) byte.
   KV payloads are raw binary and routinely contain that byte, so every
   `os.open` on NVMe session files (`.mla.blk`, `.mla.box`, and `.mla.sbox`)
   carries `O_BINARY` through `_open_tracked()`.

3. **No `os.pread` / `os.pwrite` on Windows.** Fallback emulation must not use
   `os.dup` + `os.lseek`: on Windows a duplicated handle shares the file offset
   with the original, so concurrent NVMe thread-pool readers race on that
   shared offset and silently read or write the wrong region. `torch_mla.py`
   tracks `fd -> path` in `_FD_PATHS` (cleaned on `_close_tracked()`) and
   reopens an independent handle per call on Windows.

4. **Windows `nvcc` `-DUSE_CUDA=1` flag (`pytorch#148317`).** When compiling
   [`horizonkv/csrc/flash_decode_int8.cu`](horizonkv/csrc/flash_decode_int8.cu)
   with MSVC + CUDA on Windows, [`horizonkv/flash_decode_cuda.py`](horizonkv/flash_decode_cuda.py)
   automatically passes `-DUSE_CUDA=1` in `extra_cuda_cflags` to avoid the
   upstream PyTorch Windows header conflict.

## Limitations

- **Apple Silicon MLX path is not available on Windows.** `horizonkv.attach`,
  the `hkv` CLI attach flow, GQA dense models (Llama, Qwen2/3, Mistral, Phi3),
  and the fused Metal FlashDecoding kernels are MLX/Metal-specific. The
  PyTorch/CUDA MLA backend covers DeepSeek-V2/V3/R1 and Kimi-K2 MLA models on
  NVIDIA GPUs instead.
- **NVMe Direct-I/O page-cache bypass differs.** macOS uses `F_NOCACHE` and
  Linux uses `fdatasync` + `POSIX_FADV_DONTNEED`. On Windows the cold-stream
  path uses standard binary file I/O with explicit sync; the persistent cold
  Host RAM accounting (`0 B`) still holds on chronological NVMe streams
  (verified in the RTX 5070 receipt), though OS page-cache accounting differs
  from POSIX Direct-I/O semantics.
- **Linux-only benchmarks and Zig POSIX core.** The Linux `O_DIRECT` A/B
  microbenchmark (`scripts/bench_direct_io_ab.py`) targets Linux, and the
  optional Zig native shared library (`horizonkv/_native/hkv_native.zig`)
  targets macOS and Linux POSIX hosts; Windows uses the automatic Python/NumPy
  and PyTorch paths.
