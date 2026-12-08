*This project has been created as part of the 42 curriculum by jaatif-a, dzhambal.*

# Agent Smith

## Description

**Agent Smith** is a secure, modular autonomous coding agent framework built in Python 3.10+ that solves algorithmic programming tasks (**MBPP**) and real-world GitHub repository issues (**SWE-bench**) through an iterative **Thought → Code → Observation** execution loop.

Rather than relying on rigid JSON tool-calling schemas, Agent Smith equips Large Language Models (LLMs) with a **stateful Python execution sandbox** connected dynamically to **Model Context Protocol (MCP)** tool servers. The agent reasons in natural language, writes executable Python snippets invoking discovered MCP tools, observes real stdout/stderr feedback, and iterates until tests pass and `final_answer()` is called.

### Key Capabilities
- **Pure-Stdlib Process Sandbox (`sandbox/`):** Persistent worker process isolated via `sys.addaudithook`, AST/import allowlisting, restricted builtins, filesystem path sandboxing, `resource.setrlimit` memory caps, and hard wall-clock timeouts (`SIGKILL` recovery).
- **Dynamic MCP Integration (`sandbox/mcp_client.py`):** Connects to MCP servers over both `stdio` and `streamable-http`, discovers tools and JSON schemas at runtime, injects callable Python stubs into the sandbox globals, and auto-generates the tool manual inserted into the LLM system prompt.
- **Multi-Provider LLM Client (`core/llm_client.py`):** OpenAI-compatible HTTP client supporting round-robin API key rotation across multiple tokens per provider, `Retry-After`-aware exponential backoff, and cross-provider fallback via `models_config.json`.
- **Two Specialized Autonomous Agents:**
  - `agent_mbpp`: Solves standalone algorithmic functions under strict cumulative budgets (`<= 10` iterations, `<= 6,000` input tokens, `<= 1,500` output tokens, `<= 120s`).
  - `agent_swebench`: Manages isolated Docker containers per issue, explores repositories at `/testbed`, applies syntax-checked edits, runs test suites, and outputs clean `git diff` patches (`<= 30` iterations, `<= 300,000` input tokens, `<= 10,000` output tokens, `<= 900s`).

---

## Instructions

### Prerequisites
- **Python 3.10+** and **[uv](https://docs.astral.sh/uv/)**
- **Docker** daemon running locally (required for SWE-bench container execution and evaluation)
- At least one free-tier API key from an OpenAI-compatible provider (**OpenRouter**, **Cohere**, **Google AI Studio**, or **Groq**)

### Installation

```bash
git clone <repository-url> Agent-Smith
cd Agent-Smith
uv sync
```

### Environment Configuration
Create a `.env` file in the repository root (already excluded in `.gitignore`). Multiple keys per provider can be supplied either comma-separated or with `_1`, `_2`, ... suffixes for automatic round-robin rotation:

```env
OPENROUTER_API_KEY="sk-or-v1-key1,sk-or-v1-key2"
COHERE_API_KEY="your-cohere-api-key"
GEMINI_API_KEY="your-google-ai-studio-key"
GROQ_API_KEY="your-groq-api-key"
```

### Interactive Sandbox CLI
Inspect the dynamically generated MCP tool manual or run interactive Python sessions inside the restricted sandbox:

```bash
# Inspect auto-generated SWE-bench MCP manual
TESTBED_PATH=. uv run sandbox --mcp-stdio "python mcp_tools_swebench.py" --show-manual

# Start interactive sandbox REPL with custom config
uv run sandbox --config sandbox_template.json --mcp-stdio "python mcp_tools_mbpp.py"
```

### Running the Autonomous Agents

```bash
# 1. Solve an MBPP task (using explicit model/provider or configured alias)
uv run python -m agent_mbpp \
  --task-file cache/mbpp_task.json \
  --output cache/mbpp_solution.json \
  --model-name "nvidia/nemotron-3.5-super-vl:free" \
  --provider-url "[https://openrouter.ai/api/v1](https://openrouter.ai/api/v1)"

# Or using a preset alias from models_config.json with automatic fallback:
uv run python -m agent_mbpp \
  --task-file cache/mbpp_task.json \
  --output cache/mbpp_solution.json \
  --model openrouter-nemotron-3.5 --fallback

# 2. Solve a SWE-bench task
uv run python -m agent_swebench \
  --task-file cache/swebench_task.json \
  --output cache/swebench_solution.json \
  --model-name "nvidia/nemotron-3.5-super-vl:free" \
  --provider-url "[https://openrouter.ai/api/v1](https://openrouter.ai/api/v1)"
```

### Reproducing the Multi-Model Benchmark

```bash
uv run python run_benchmark.py \
  --models openrouter-nemotron-3.5 command-a-03-2025 gemini-3.5-flash-lite muse-ember-1.1 gemini-3.1-flash-lite \
  --ablation-model command-a-03-2025
```

---

## System Architecture

```text
Agent-Smith/
├── core/
│   ├── schemas.py          # Pydantic models (SolutionOutput, StepMetrics, SandboxConfig, TaskInputs)
│   ├── models_config.py    # Model registry loader, benchmark defaults & cross-provider fallback resolver
│   ├── llm_client.py       # OpenAI-compatible HTTP client with key rotation & Retry-After backoff
│   ├── code_extractor.py   # Robust ```python ... ``` extraction & formatting feedback
│   ├── agent_loop.py       # Budget-aware Thought -> Code -> Observation orchestrator
│   └── docker_manager.py   # SWE-bench Docker container lifecycle manager (start, exec, cleanup)
├── sandbox/
│   ├── config.py           # JSON configuration loader & defaults
│   ├── security.py         # Pure-stdlib AST validator, import/builtin filter & sys.addaudithook
│   ├── worker.py           # Persistent child worker process (JSON-lines over stdin/stdout)
│   ├── executor.py         # Parent supervisor with timeout enforcement, crash recovery & MCP bridge
│   ├── mcp_client.py       # Async-to-sync MCP client (stdio + streamable-http) & manual generator
│   └── cli.py              # Interactive REPL & --show-manual CLI entry point (`sandbox`)
├── mcp_tools_mbpp.py       # FastMCP server for MBPP isolated test execution
├── mcp_tools_swebench.py   # FastMCP server exposing 9 repository engineering tools
├── agent_mbpp.py           # CLI & runner for MBPP benchmark tasks
├── agent_swebench.py       # CLI & runner for SWE-bench repository issues
├── run_benchmark.py        # Multi-model & ablation evaluation harness
├── models_config.json      # Free-tier model & provider registry
├── sandbox_template.json   # Default sandbox security & resource policy
├── BENCHMARK_REPORT.md     # Detailed empirical evaluation across 5 models & 3 providers
└── benchmark_results/      # Backing SolutionOutput JSON traces for all benchmark & ablation runs
```

---

## Agent Loop Explanation

Both `agent_mbpp` and `agent_swebench` share `AgentOrchestrator` (`core/agent_loop.py`), which enforces cumulative token, iteration, and wall-clock budgets on every turn:

1. **Dynamic Prompt Construction:** At startup, `SandboxExecutor` queries the connected MCP server (`list_tools`) and builds a Markdown manual containing each tool's signature, docstring, and parameter types. This manual is injected directly into the system prompt alongside a worked `Thought → Code → Observation` example.
2. **LLM Generation:** `LLMClient.generate()` sends the conversation history with stop sequences (`<end_code>`) and records exact prompt/completion token counts, latency (`request_time_ms`), and retry counts.
3. **Code Extraction & Recovery:** `extract_code()` parses the first fenced ```` ```python ... ``` ```` block. If the model outputs plain text without a valid code fence, the orchestrator appends a structured `[extraction_error]` observation and lets the model self-correct on the next turn without crashing.
4. **Stateful Sandbox Execution:** The extracted Python snippet runs inside the persistent sandbox worker, preserving local variables across steps while routing MCP tool calls (`run_tests(...)`, `read_file(...)`, `edit_file(...)`, etc.) back to the MCP server.
5. **Termination & Metrics:** When the agent invokes `final_answer(result)`, the loop terminates immediately and serializes a validated `SolutionOutput` artifact containing the final code/diff, full step-by-step trace (`StepMetrics`), and cumulative resource totals.

---

## Sandbox Design

The sandbox (`sandbox/`) is implemented strictly with the Python standard library (without `RestrictedPython`) using **defense-in-depth** across two layers:

1. **Process & Resource Isolation (`sandbox/worker.py`, `sandbox/executor.py`):**
   - Code runs in a dedicated child subprocess communicating via JSON-lines over pipes.
   - `resource.setrlimit` enforces address-space (`RLIMIT_AS`) and CPU time caps inside the worker, while the parent supervisor enforces strict wall-clock timeouts (`SIGKILL` on hang) and transparently respawns a fresh worker if a step times out or crashes.
   - `os.chdir` moves the worker into `/tmp/agent` so relative file operations stay confined.
2. **Runtime & Static Security Controls (`sandbox/security.py`):**
   - **Pre-execution AST inspection:** Blocks `eval`, `exec`, `compile`, `open` (replaced by a path-checked wrapper), `getattr`/`setattr`/`delattr`/`vars`/`globals`/`locals`, and dunder attribute traversal (`__subclasses__`, `__builtins__`, `__globals__`, etc.) to prevent sandbox escapes.
   - **Import allowlisting:** Custom `__import__` hook permits only explicitly authorized modules (supports wildcards such as `math.*`, `collections.*`) and blocks dangerous modules (`os`, `subprocess`, `socket`, `ctypes`, `importlib`, `shutil`, `sys`, etc.).
   - **Kernel/Interpreter Audit Hook (`sys.addaudithook`):** Intercepts low-level events at runtime—blocking all network operations (`socket.*`, `urllib.*`), process spawning (`os.system`, `os.exec`, `subprocess.*`), dynamic native library loading (`ctypes.*`), and any filesystem access (`open`, `os.listdir`, `os.stat`, `os.remove`, etc.) outside `allowed_directories` (`/testbed` and `/tmp/agent`).

---

## Tool Implementation Details

### MBPP MCP Server (`mcp_tools_mbpp.py`)
Exposes `run_tests(code, test_list, test_imports, timeout_seconds)` over FastMCP (`stdio` or `streamable-http`). Each invocation executes candidate code and assertions inside an isolated temporary subprocess with a strict timeout, returning structured pass/fail diagnostics and traceback details without polluting the persistent sandbox namespace.

### SWE-bench MCP Server (`mcp_tools_swebench.py`)
Exposes **9 repository engineering tools** operating either locally against `TESTBED_PATH` or inside the active issue container via `docker exec` (`SWEBENCH_CONTAINER`):
- **Navigation & Search:** `list_files`, `search_code`, `search_function_or_class_definition_in_code` (AST-based symbol lookup with line numbers), and `find_references`.
- **Inspection:** `read_file` (line-numbered window reading) and `get_file_outline` (AST class/function skeleton).
- **Editing & Verification:** `edit_file` (exact substring replacement with pre-commit `ast.parse` syntax validation), `run_tests` (executes the task's evaluation test command or `pytest`), `run_command` (general shell commands inside `/testbed`), and `get_patch` (`git diff` generator).

---

## Benchmark Results & Analysis

We evaluated **5 free-tier models across 3 providers** (OpenRouter, Cohere, Google AI Studio) on 3 SWE-bench Verified tasks (`pydata__xarray-4629`, `sympy__sympy-14711`, `sympy__sympy-13480`), plus a controlled **few-shot vs. zero-shot prompt ablation** on `command-a-03-2025`. Full tables, intermediary metrics, and traces are documented in [`BENCHMARK_REPORT.md`](BENCHMARK_REPORT.md).

| Model | Provider | Solve Rate | Avg Iters | Total In Tokens | Total Out Tokens | Avg Time (s) | Retries |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `openrouter-nemotron-3.5` | OpenRouter | **3/3 (100%)** | **6.7** | **83,286** | 3,289 | **31.7s** | **0** |
| `command-a-03-2025` | Cohere | **3/3 (100%)** | 7.3 | 152,257 | **1,893** | 42.1s | **0** |
| `gemini-3.5-flash-lite` | Google AI Studio | **3/3 (100%)** | 10.0 | 203,381 | 4,305 | 262.7s | 21 |
| `muse-ember-1.1` | OpenRouter | 2/3 (66.7%) | 9.7 | 311,550 | 17,470 | 39.8s | 11 |
| `gemini-3.1-flash-lite` | Google AI Studio | 2/3 (66.7%) | 17.3 | 418,187 | 7,106 | 108.3s | 16 |

### Key Findings
- **Best Overall Pipeline Choice:** `openrouter-nemotron-3.5` (`nvidia/nemotron-3.5-super-vl:free`) solved 100% of tasks in an average of **6.7 iterations** and **31.7s** with zero retries, locating the target file on Step 1 in every task. `command-a-03-2025` (Cohere) matched the 100% solve rate with **0 retries** and the lowest output token footprint (**631 tokens/task**).
- **Reasoning Tokens vs. Hard Output Budgets:** `muse-ember-1.1` failed `sympy__sympy-14711` by hitting the 10,000-token output cap due to unexposed thinking tokens billed as completion tokens.
- **Prompt Ablation Impact:** Removing the worked `Thought → Code → Observation` example from `command-a-03-2025` increased output token consumption by **+519.8%** (`1,893` → `11,732` tokens), increased iterations by **+72.7%** (`22` → `38`), and delayed first target-file access from Step **1.33** to Step **3.33**.

---

## Resources

### Technical References
- [Model Context Protocol (MCP) Python SDK](https://github.com/modelcontextprotocol/python-sdk)
- [SWE-bench: Can Language Models Resolve Real-World GitHub Issues?](https://www.swebench.com/)
- [MBPP (Mostly Basic Python Problems) Benchmark](https://github.com/google-research/google-research/tree/master/mbpp)
- [Python `sys.addaudithook` & PEP 578 Runtime Auditing Documentation](https://docs.python.org/3/library/sys.html#sys.addaudithook)
- [CodeAct: Executable Code Actions Elicit Better LLM Agents (Wang et al., 2024)](https://arxiv.org/abs/2402.01030)

### AI Assistance Disclosure
In accordance with 42 curriculum guidelines on AI usage:
- **How AI was used:** An AI coding assistant was used as a pair-programming collaborator to design module boundaries, draft boilerplate for Pydantic schemas, MCP server tool wrappers, and `sys.addaudithook` security rules, and debug edge cases in provider HTTP compatibility and benchmark automation.
- **Verification & Ownership:** Every module (`sandbox/security.py`, `sandbox/worker.py`, `sandbox/executor.py`, `sandbox/mcp_client.py`, `core/llm_client.py`, `core/agent_loop.py`, `mcp_tools_*.py`, and `agent_*.py`) was manually reviewed, tested against the evaluation harness (`moulinette_eval`), and validated empirically through live multi-provider benchmark runs.