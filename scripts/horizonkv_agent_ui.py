#!/usr/bin/env python3
"""Small Windows-friendly Tkinter UI for local HorizonKV retrieval and chat."""

from __future__ import annotations

import hashlib
import os
import queue
import sys
import threading
from pathlib import Path
from tkinter import BooleanVar, StringVar, TclError, Tk, filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText
from typing import Callable, TypeVar

sys_path_root = (
    Path(sys._MEIPASS)
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS")
    else Path(__file__).resolve().parents[1]
)
if str(sys_path_root) not in sys.path:
    sys.path.insert(0, str(sys_path_root))

from horizonkv import IntelligentRetrievalIndex, LocalHuggingFaceAgent, RetrievalHit
from horizonkv.agent_knowledge import seed_agent_knowledge

T = TypeVar("T")
_CHUNK_CHARS = 1400
_CHUNK_OVERLAP = 180
_MAX_FILE_BYTES = 8 * 1024 * 1024
_SUPPORTED_SUFFIXES = {
    ".md",
    ".py",
    ".rst",
    ".txt",
    ".json",
    ".yaml",
    ".yml",
    ".toml",
}


def _default_model_path() -> str:
    if getattr(sys, "frozen", False):
        bundled = (
            Path(sys.executable).resolve().parent
            / "models"
            / "Qwen2.5-1.5B-Instruct"
        )
        if bundled.is_dir():
            return str(bundled)
    return "Qwen/Qwen2.5-1.5B-Instruct"


def _chunks(text: str) -> list[str]:
    normalized = text.strip()
    if not normalized:
        return []
    chunks = []
    start = 0
    while start < len(normalized):
        end = min(start + _CHUNK_CHARS, len(normalized))
        if end < len(normalized):
            boundary = normalized.rfind("\n", start + _CHUNK_CHARS // 2, end)
            if boundary > start:
                end = boundary
        chunk = normalized[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(normalized):
            break
        start = max(start + 1, end - _CHUNK_OVERLAP)
    return chunks


def _index_directory(model_key: str) -> Path:
    base = Path(
        os.environ.get(
            "LOCALAPPDATA",
            str(Path.home() / "AppData" / "Local"),
        )
    )
    return base / "HorizonKV" / "agent-ui" / model_key / "retrieval.sqlite"


class HorizonKVAgentUI:
    def __init__(self, root: Tk) -> None:
        self.root = root
        self.root.title("HorizonKV Local Agent")
        self.root.geometry("860x680")
        self.root.minsize(680, 520)
        self.tasks: queue.Queue[Callable[[], None] | None] = queue.Queue()
        self.worker_thread = threading.Thread(
            target=self._worker_loop, name="horizonkv-ui-worker", daemon=True
        )
        self.worker_thread.start()
        self.closing = False
        self.agent: LocalHuggingFaceAgent | None = None
        self.index: IntelligentRetrievalIndex | None = None

        self.model_var = StringVar(value=_default_model_path())
        self.download_var = BooleanVar(value=False)
        self.status_var = StringVar(
            value="Choose a local model, or enable download, then load it."
        )

        outer = ttk.Frame(root, padding=12)
        outer.pack(fill="both", expand=True)
        outer.columnconfigure(0, weight=1)
        outer.rowconfigure(2, weight=1)

        model_frame = ttk.LabelFrame(outer, text="Local LLM", padding=8)
        model_frame.grid(row=0, column=0, sticky="ew")
        model_frame.columnconfigure(0, weight=1)
        ttk.Entry(model_frame, textvariable=self.model_var).grid(
            row=0, column=0, sticky="ew", padx=(0, 8)
        )
        self.load_button = ttk.Button(
            model_frame, text="Load model", command=self._load_model
        )
        self.load_button.grid(row=0, column=1, sticky="e")
        ttk.Checkbutton(
            model_frame,
            text="Allow downloading from Hugging Face if not cached",
            variable=self.download_var,
        ).grid(row=1, column=0, columnspan=2, sticky="w", pady=(6, 0))

        controls = ttk.Frame(outer)
        controls.grid(row=1, column=0, sticky="ew", pady=(10, 8))
        self.add_files_button = ttk.Button(
            controls,
            text="Add local text/code files",
            command=self._choose_files,
            state="disabled",
        )
        self.add_files_button.pack(side="left")
        self.ask_button = ttk.Button(
            controls, text="Ask", command=self._ask, state="disabled"
        )
        self.ask_button.pack(side="right")

        self.transcript = ScrolledText(outer, wrap="word", state="disabled")
        self.transcript.grid(row=2, column=0, sticky="nsew")
        self.query = ttk.Entry(outer)
        self.query.grid(row=3, column=0, sticky="ew", pady=(8, 0))
        self.query.bind("<Return>", lambda _event: self._ask())
        ttk.Label(outer, textvariable=self.status_var).grid(
            row=4, column=0, sticky="w", pady=(8, 0)
        )
        root.protocol("WM_DELETE_WINDOW", self._close)

    def _worker_loop(self) -> None:
        while True:
            action = self.tasks.get()
            try:
                if action is None:
                    return
                action()
            finally:
                self.tasks.task_done()

    def _background(
        self,
        action: Callable[[], T],
        success: Callable[[T], None],
        *,
        on_error: Callable[[Exception], None] | None = None,
    ) -> None:
        def run() -> None:
            try:
                result = action()
            except Exception as error:
                if self.closing:
                    return
                if on_error is None:
                    self._notify(lambda error=error: self._set_status(f"Error: {error}"))
                else:
                    self._notify(lambda error=error: on_error(error))
                return
            self._notify(lambda result=result: success(result))

        self.tasks.put(run)

    def _notify(self, callback: Callable[[], None]) -> None:
        if self.closing:
            return
        try:
            self.root.after(0, callback)
        except TclError:
            self.closing = True

    def _set_status(self, value: str) -> None:
        self.status_var.set(value)

    def _set_chat_enabled(self, enabled: bool) -> None:
        state = "normal" if enabled else "disabled"
        self.ask_button.configure(state=state)
        self.add_files_button.configure(state=state)

    def _load_model(self) -> None:
        model_id = self.model_var.get().strip()
        if not model_id:
            messagebox.showerror("Model required", "Enter a local model path or Hugging Face model ID.")
            return
        allow_download = self.download_var.get()
        self.load_button.configure(state="disabled")
        self._set_status("Loading the local LLM; this may take a few minutes…")

        def load() -> tuple[LocalHuggingFaceAgent, IntelligentRetrievalIndex, int]:
            agent = LocalHuggingFaceAgent(
                model_id,
                local_files_only=not allow_download,
                max_length=768,
                max_new_tokens=32,
            )
            model_key = hashlib.sha256(model_id.encode("utf-8")).hexdigest()[:20]
            database = _index_directory(model_key)
            database.parent.mkdir(parents=True, exist_ok=True)
            index = IntelligentRetrievalIndex(database, embedding_dim=agent.embedding_dim)
            try:
                guide_count = seed_agent_knowledge(index, agent)
            except Exception:
                index.close()
                raise
            self.agent, self.index = agent, index
            return agent, index, guide_count

        def loaded(
            result: tuple[LocalHuggingFaceAgent, IntelligentRetrievalIndex, int]
        ) -> None:
            self.agent, self.index, guide_count = result
            self.load_button.configure(state="disabled", text="Model loaded")
            self._set_chat_enabled(True)
            self._set_status(
                f"Ready on {self.agent.device}. HorizonKV guide ready "
                f"({guide_count} entries); ask now or add local files."
            )

        def failed(error: Exception) -> None:
            self.load_button.configure(state="normal")
            self._set_status(f"Could not load model: {error}")
            messagebox.showerror("Model load failed", str(error))

        self._background(load, loaded, on_error=failed)

    def _choose_files(self) -> None:
        paths = filedialog.askopenfilenames(
            title="Choose local documents",
            filetypes=[
                ("Text and code files", "*.md *.py *.rst *.txt *.json *.yaml *.yml *.toml"),
                ("All files", "*.*"),
            ],
        )
        if not paths:
            return
        self.add_files_button.configure(state="disabled")
        self.ask_button.configure(state="disabled")
        self._set_status(f"Reading and indexing {len(paths)} file(s)…")

        def index_files() -> int:
            if self.agent is None or self.index is None:
                raise RuntimeError("Load a local model before adding documents.")
            records: list[tuple[str, str, str]] = []
            for raw_path in paths:
                path = Path(raw_path)
                if path.suffix.lower() not in _SUPPORTED_SUFFIXES:
                    continue
                if path.stat().st_size > _MAX_FILE_BYTES:
                    raise ValueError(f"{path.name} exceeds the 8 MiB per-file limit.")
                text = path.read_text(encoding="utf-8-sig")
                for position, chunk in enumerate(_chunks(text)):
                    item_id = f"{path.resolve()}#chunk-{position}"
                    records.append((item_id, str(path), chunk))
            if not records:
                raise ValueError("No supported, non-empty text or code files were selected.")
            vectors = self.agent.embed_many([record[2] for record in records])
            for (item_id, source, chunk), vector in zip(records, vectors):
                self.index.add_document(
                    item_id,
                    chunk,
                    vector,
                    metadata={"source": source},
                )
            return len(records)

        def indexed(count: int) -> None:
            self._set_chat_enabled(True)
            self._set_status(f"Indexed {count} text chunk(s). Ask a question.")

        def failed(error: Exception) -> None:
            self._set_chat_enabled(True)
            self._set_status(f"Could not index documents: {error}")
            messagebox.showerror("Document indexing failed", str(error))

        self._background(index_files, indexed, on_error=failed)

    def _ask(self) -> None:
        question = self.query.get().strip()
        if not question or self.agent is None or self.index is None:
            return
        self.query.delete(0, "end")
        self.ask_button.configure(state="disabled")
        self.add_files_button.configure(state="disabled")
        self._append("You", question)
        self._set_status("Searching local documents and preparing an answer…")

        def answer() -> tuple[str, tuple[RetrievalHit, ...], int]:
            if self.agent is None or self.index is None:
                raise RuntimeError("Load a local model before asking a question.")
            embedding = self.agent.embed(question)
            result = self.index.retrieve(
                embedding,
                top_k=5,
                graph_hops=0,
                planner=self.agent.planner_for(question),
                max_refinements=1,
                confidence_threshold=0.55,
                ambiguity_threshold=0.05,
                vector_pool=32,
            )
            if not result.hits:
                return (
                    "I couldn't find supporting passages. Add relevant local files and try again.",
                    (),
                    0 if result.trace is None else result.trace.planner_calls,
                )
            text = self.agent.generate_answer(
                question, result.hits, max_new_tokens=160
            )
            calls = 0 if result.trace is None else result.trace.planner_calls
            return text, result.hits, calls

        def answered(result: tuple[str, tuple[RetrievalHit, ...], int]) -> None:
            text, hits, calls = result
            if hits:
                sources = sorted(
                    {
                        str(hit.metadata["source"])
                        for hit in hits
                        if hit.metadata.get("source")
                    }
                )
                if sources:
                    text += "\n\nSources:\n" + "\n".join(f"- {source}" for source in sources)
            self._append("Agent", text)
            self._set_chat_enabled(True)
            self._set_status(f"Done. Retrieval agent made {calls} LLM refinement call(s).")

        def failed(error: Exception) -> None:
            self._append("Error", str(error))
            self._set_chat_enabled(True)
            self._set_status("The request failed; see the error in the chat.")

        self._background(answer, answered, on_error=failed)

    def _append(self, speaker: str, message: str) -> None:
        self.transcript.configure(state="normal")
        self.transcript.insert("end", f"{speaker}:\n{message}\n\n")
        self.transcript.see("end")
        self.transcript.configure(state="disabled")

    def _close(self) -> None:
        self.closing = True

        def close_resources() -> None:
            if self.index is not None:
                self.index.close()
            self.tasks.put(None)

        self.tasks.put(close_resources)
        self.root.destroy()


def main() -> int:
    root = Tk()
    HorizonKVAgentUI(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
