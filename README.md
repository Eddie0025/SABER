# SABER — Specialist Agent-Based Expert Reasoning

SABER is a local-first AI reasoning system and cross-platform native desktop application (**macOS** & **Windows**) built on **Qwen3-8B** (`mlx-community/Qwen3-8B-4bit` on Apple Silicon MLX, with PyTorch CUDA/MPS/CPU fallback).

It combines a two-tier intent router, domain-specialized system prompts, a dynamic offline-first Knowledge Base (**Sentinel**), deterministic AST math evaluation, and workspace tools — wrapped in a minimalist **Black / White** native desktop interface.

---

## Key Features

- **Native Desktop App (`saber`)**: Runs as a standalone OS window via `pywebview` on both macOS and Windows (no manual browser tab required).
- **Two-Tier Intent Routing**:
  - **Tier 1 (`<1ms`)**: Fast-path casual chat detection — the bare model replies immediately via token streaming.
  - **Tier 2**: Semantic domain routing across `cybersecurity`, `python`, `javascript`, `sql`, `finance`, `medical`, `science`, `architecture_qa`, `architecture_planner`, `humanities`, `engineering`, `reasoning`, and `coding` (plus custom user-defined specialists).
- **Three Reasoning Modes**:
  - **Bolt**: Direct fast generation with tool support and no `<think>` overhead.
  - **Reason (`1_sentinel`)**: Extended `<think>` reasoning trace with inline `<<CALC:>>` and `<<SENTINEL:>>` tool execution.
  - **Deep Thinking (`2_sentinel`)**: Two-pass reasoning with automatic post-generation `SentinelVerifier` KB verification and evidence-based reflection.
- **Dynamic Sentinel Knowledge Base**:
  - KB-first semantic search (`BAAI/bge-base-en-v1.5`) over local SQLite domain databases in `data/offline_kb/`.
  - Automatic online fallback on misses, embedding + write-back to the local KB, hit tracking, and LRU eviction (`max_kb_entries=10000`).
- **System File Tree & 3 OS-Integrated Access Modes**:
  - Scans your system into a live-refreshing file/folder tree (`SystemTreeIndexer`) with native OS folder authorization (`NSOpenPanel` on macOS, `IFileOpenDialog` on Windows).
  - **All Access (`autonomous`)**: Autonomous `READ`, `WRITE`, and `BASH` execution.
  - **Hybrid (`hybrid`)**: Free file reads & tree browsing; prompts HITL approval before any modification.
  - **No Access (`restricted`)**: Blocks all system scanning, file I/O, and shell execution.
- **Pure Monochrome UI**: Switchable **Black** / **White** theme, KaTeX math rendering, syntax-highlighted code blocks, file attachments, and multi-turn conversation history.

---

## Quick Start (Install & Run)

### 1. Install
Requires **Python 3.9+**.

**Install directly from GitHub:**
```bash
pip install git+https://github.com/Eddie0025/SABER.git
```

**Or clone and install locally:**
```bash
git clone https://github.com/Eddie0025/SABER.git
cd SABER
pip install -e .
```

*(On Apple Silicon Macs, `mlx` and `mlx-lm` are installed automatically via environment markers.)*

### 2. Run
Once installed, launch SABER from any terminal with a single command:

```bash
saber
```

Other entrypoints:
- **`saber-web --live`**: Run the local web server directly (default `http://127.0.0.1:7860`).
- **`saber-cli`**: Run the interactive terminal CLI (`chat.py`).
- **Windows direct launcher**: `run.bat` (or `python saber_app.py`).
- **macOS direct launcher**: `python3 saber_app.py`.

---

## Configuration

Core settings live in [`saber/config.py`](saber/config.py) and runtime preferences (`temperature`, `model_path`, `access_mode`, `theme`, `scan_roots`) are persisted in `saber/app_settings.json` (editable from the in-app **Settings** modal):

| Setting | Default | Notes |
| :--- | :--- | :--- |
| `BASE_MODEL` | `Qwen/Qwen3-8B` | PyTorch CUDA / MPS / CPU |
| `MLX_MODEL_ID` | `mlx-community/Qwen3-8B-4bit` | Apple Silicon 4-bit MLX |
| `DEFAULT_MAX_NEW_TOKENS` | `8192` | Standard generation cap |
| `DEFAULT_THINKING_MAX_TOKENS` | `16384` | `thinking_mode=True` & long-form domains |
| `SessionContext.max_turns` | `20` | Keeps up to 40 messages per session |

### Optional Environment Variables
Evaluation scripts that call external APIs read credentials from environment variables (no keys are stored in the repository):
- `HF_TOKEN` — Hugging Face Hub access for gated datasets.
- `OPENROUTER_API_KEY` — External LLM judge benchmarks.

---

## Project Structure

```text
SABER/
├── saber_app.py              # Native desktop entrypoint (`saber`)
├── app.py                    # Embedded HTTP/SSE server & Web UI API (`saber-web`)
├── chat.py                   # Interactive terminal CLI (`saber-cli`)
├── pyproject.toml            # Package metadata & console scripts
├── requirements.txt          # Python dependencies
├── run.sh / run.bat          # macOS / Windows launchers
├── saber/
│   ├── config.py             # Models, domains, prompts, tool & formatting rules
│   ├── orchestrator.py       # 2-tier router, thinking separation, 2-pass Sentinel
│   ├── specialist.py         # MLX / PyTorch streaming engine, LoopMonitor, HITL
│   ├── sentinel.py           # Dynamic SQLite + embedding KB verifier
│   ├── meta_reasoner.py      # Multi-specialist synthesis
│   ├── context.py            # Multi-turn SessionContext
│   ├── cot_maintainer.py     # Structured Chain-of-Thought tracker
│   ├── coding/               # CodingPlanner, CodeSentinel, SharedMemory
│   ├── tools/                # calculator, workspace, fs_indexer, os_permissions
│   └── eval/                 # Benchmark & grading pipelines
├── web/                      # Monochrome Black/White UI (HTML, CSS, JS, KaTeX)
├── scripts/                  # Evaluation & KB maintenance scripts
└── tests/                    # Unit test suite (`unittest`)
```

---

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```
