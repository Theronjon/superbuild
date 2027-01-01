#!/usr/bin/env python3
"""Measure confidence-gated local LLM retrieval against forced LLM refinement."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

_DOCUMENTS = (
    (
        "prompt-cache",
        "HorizonKV restores serialized llama.cpp prompt context for an exact "
        "matching token prefix, allowing the model to skip prompt prefill.",
    ),
    (
        "windows-io",
        "Windows binary archive access uses O_BINARY and independent file handles "
        "for positional reads and writes.",
    ),
    (
        "agent-policy",
        "A retrieval agent can refine ambiguous search queries with a local language "
        "model and stop when confidence is sufficient.",
    ),
    (
        "storage-format",
        "Radix cold-store records use chained keys, checksums, and versioned headers.",
    ),
)
_QUERY = (
    "HorizonKV restores serialized llama.cpp prompt context for an exact "
    "matching token prefix, allowing the model to skip prompt prefill."
)


def _peak_process_rss_bytes() -> int:
    """Return peak resident memory for this benchmark process."""
    if os.name == "nt":
        from ctypes import wintypes

        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        get_current_process = kernel32.GetCurrentProcess
        get_current_process.restype = wintypes.HANDLE
        get_memory_info = psapi.GetProcessMemoryInfo
        get_memory_info.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(ProcessMemoryCounters),
            wintypes.DWORD,
        ]
        get_memory_info.restype = wintypes.BOOL
        if not get_memory_info(
            get_current_process(), ctypes.byref(counters), counters.cb
        ):
            raise ctypes.WinError(ctypes.get_last_error())
        return int(counters.PeakWorkingSetSize)

    import resource

    peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return peak if sys.platform == "darwin" else peak * 1024


def _measure(action: Callable[[], object], repetitions: int) -> list[float]:
    action()
    samples = []
    for _ in range(repetitions):
        started = time.perf_counter()
        action()
        samples.append((time.perf_counter() - started) * 1000.0)
    return samples


def run_benchmark(
    *,
    model: str,
    download_model: bool = False,
    device: str | None = None,
    repetitions: int = 3,
) -> dict[str, object]:
    if isinstance(repetitions, bool) or not isinstance(repetitions, int) or repetitions < 1:
        raise ValueError("repetitions must be a positive integer.")

    import numpy as np

    from horizonkv import IntelligentRetrievalIndex, LocalHuggingFaceAgent

    agent = LocalHuggingFaceAgent(
        model,
        device=device,
        local_files_only=not download_model,
        max_new_tokens=16,
    )
    query_embedding = agent.embed(_QUERY)
    distractor = np.zeros_like(query_embedding)
    distractor[0] = 1.0
    distractor -= query_embedding * query_embedding[0]
    if float(np.linalg.norm(distractor)) < 1e-6:
        distractor = np.zeros_like(query_embedding)
        distractor[1] = 1.0
        distractor -= query_embedding * query_embedding[1]
    distractor /= np.linalg.norm(distractor)
    planner = agent.planner_for(_QUERY)

    with tempfile.TemporaryDirectory(prefix="hkv-local-agent-") as directory:
        database = Path(directory) / "retrieval.sqlite"
        with IntelligentRetrievalIndex(database, embedding_dim=agent.embedding_dim) as index:
            if not index.fts5_available:
                raise RuntimeError("The benchmark requires SQLite built with FTS5.")
            embeddings = (query_embedding, distractor, distractor, distractor)
            for (item_id, text), embedding in zip(_DOCUMENTS, embeddings):
                index.add_document(item_id, text, embedding)

            def retrieve(**options):
                return index.retrieve(
                    query_embedding,
                    query_text=_QUERY,
                    top_k=3,
                    graph_hops=0,
                    **options,
                )

            baseline = retrieve()

            def gated_retrieval():
                result = retrieve(
                    planner=planner,
                    max_refinements=1,
                    confidence_threshold=0.55,
                    ambiguity_threshold=0.05,
                )
                if result.trace is None or result.trace.planner_calls != 0:
                    raise RuntimeError(
                        "The benchmark's confident query unexpectedly invoked the LLM."
                    )
                return result

            gated = gated_retrieval()
            if not baseline.hits or baseline.hits[0].item_id != "prompt-cache":
                raise RuntimeError("The baseline did not retrieve the expected cache evidence.")
            if not gated.hits or gated.hits[0].item_id != "prompt-cache":
                raise RuntimeError("The confidence-gated agent changed the expected top result.")

            def forced_llm_retrieval():
                result = retrieve(
                    planner=planner,
                    max_refinements=1,
                    confidence_threshold=1.0,
                    ambiguity_threshold=1.0,
                )
                if result.trace is None or result.trace.planner_calls != 1:
                    raise RuntimeError(
                        "The forced-refinement control did not execute exactly one LLM call."
                    )
                return result

            baseline_samples = _measure(lambda: retrieve(), repetitions)
            gated_samples = _measure(gated_retrieval, repetitions)
            forced_samples = _measure(forced_llm_retrieval, repetitions)

    baseline_ms = statistics.median(baseline_samples)
    gated_ms = statistics.median(gated_samples)
    forced_ms = statistics.median(forced_samples)
    if forced_ms <= gated_ms:
        raise RuntimeError(
            "The confidence-gated path did not beat forced LLM refinement in this run."
        )
    return {
        "model": model,
        "device": agent.device,
        "embedding_fixture": "LLM query vector with orthogonal synthetic distractors",
        "repetitions": repetitions,
        "planner_calls_per_query": {
            "confidence_gated": 0,
            "forced_llm_control": 1,
        },
        "median_ms": {
            "retrieval_only": baseline_ms,
            "confidence_gated_agent": gated_ms,
            "forced_llm_refinement": forced_ms,
        },
        "gated_vs_forced_speedup": forced_ms / gated_ms if gated_ms > 0 else None,
        "peak_process_rss_bytes": _peak_process_rss_bytes(),
        "expected_top_result": "prompt-cache",
        "top_result_preserved": gated.hits[0].item_id == baseline.hits[0].item_id,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument(
        "--download-model",
        action="store_true",
        help="Allow downloading the selected model from Hugging Face if it is not cached.",
    )
    parser.add_argument("--device", default=None, help="Torch device (defaults to CUDA if available, else CPU).")
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run_benchmark(
        model=args.model,
        download_model=args.download_model,
        device=args.device,
        repetitions=args.repetitions,
    )
    serialized = json.dumps(result, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()
