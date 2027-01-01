from __future__ import annotations

from scripts.bench_local_llm_agent import _peak_process_rss_bytes


def test_peak_process_rss_reports_positive_bytes() -> None:
    assert _peak_process_rss_bytes() > 0
