"""MBPP Autonomous Code Agent CLI.

Usage examples:
    # Standard evaluation mode (explicit model + provider URL):
    uv run python -m agent_mbpp --task-file cache/mbpp_task.json \
        --output cache/mbpp_solution.json \
        --model-name "llama-3.3-70b-versatile" \
        --provider-url "https://api.groq.com/openai/v1"

    # Using a configured alias from models_config.json (with optional fallback):
    uv run python -m agent_mbpp --task-file cache/mbpp_task.json \
        --output cache/mbpp_solution.json --model groq-llama-70b --fallback
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from core.agent_loop import AgentBudget, AgentOrchestrator
from core.llm_client import LLMClient, LLMClientError
from core.models_config import resolve_model_candidates
from core.schemas import MBPPTaskInput, SolutionOutput
from sandbox.config import load_config
from sandbox.executor import SandboxExecutor

_DEFAULT_MBPP_SERVER = str(Path(__file__).resolve().with_name("mcp_tools_mbpp.py"))

# Hard limits defined in Section VI.1.1 (with a small wall-clock safety margin before SIGKILL)
MBPP_MAX_ITERATIONS = 10
MBPP_MAX_INPUT_TOKENS = 6_000
MBPP_MAX_OUTPUT_TOKENS = 1_500
MBPP_TIMEOUT_SECONDS = 112.0


def build_mbpp_system_prompt(sandbox_manual: str) -> str:
    """Construct a token-efficient MBPP system prompt with dynamic MCP tool docs."""
    template = """You are Agent Smith, an autonomous Python engineer.
Respond in EVERY turn with a 1-sentence `Thought:` followed immediately by ONE ```python ... ``` code block.
Do NOT mention stop tags inside your Thought; emit `<end_code>` ONLY after the closing ``` fence.

Rules:
- Never write `Observation:`; wait for real execution output.
- Test your function with `run_tests(code=..., test_list=..., test_imports=...)`.
- Once tests pass, call `final_answer(code)` with ONLY the clean function code (and needed imports, no asserts/prints).

__SANDBOX_MANUAL__

### Example
Thought: Define the function and verify it with `run_tests`.
```python
code = "def square(n):\n    return n * n"
print(run_tests(code=code, test_list=["assert square(3) == 9"]))
```
<end_code>
Observation:
{"success": true, "output": "All 1/1 tests passed."}
Thought: Tests passed; submit the solution.
```python
final_answer(code)
```
<end_code>"""
    return template.replace("__SANDBOX_MANUAL__", sandbox_manual)


def build_mbpp_user_prompt(task: MBPPTaskInput) -> str:
    """Render an :class:`MBPPTaskInput` into a clear initial user prompt."""
    imports_str = json.dumps(task.test_imports)
    tests_str = json.dumps(task.test_list, indent=2)
    return (
        f"Solve MBPP Task #{task.task_id}.\n\n"
        f"Problem Description:\n{task.task_definition.strip()}\n\n"
        f"Required Function Signature:\n```python\n{task.function_definition.strip()}\n```\n\n"
        f"Test Imports:\n{imports_str}\n\n"
        f"Test Assertions:\n{tests_str}\n\n"
        "Implement the function, verify it against the test assertions using `run_tests`, "
        "and call `final_answer(code)` once all tests pass."
    )


def run_mbpp_agent(
    task_file: str | Path,
    output_file: str | Path,
    model_name: Optional[str] = None,
    provider_url: Optional[str] = None,
    model_alias: Optional[str] = None,
    models_config_path: Optional[str] = None,
    enable_fallback: bool = False,
    env_file: Optional[str] = None,
    sandbox_config_path: Optional[str] = None,
    max_iterations: int = MBPP_MAX_ITERATIONS,
    mcp_stdio: Optional[str] = None,
    mcp_server_url: Optional[str] = None,
) -> SolutionOutput:
    """Load an MBPP task, execute the autonomous agent loop, and write ``SolutionOutput`` JSON."""
    raw_task = json.loads(Path(task_file).read_text(encoding="utf-8"))
    task = MBPPTaskInput.model_validate(raw_task)

    candidates = resolve_model_candidates(
        benchmark="mbpp",
        model_name=model_name,
        provider_url=provider_url,
        model_alias=model_alias,
        models_config_path=models_config_path,
        enable_fallback=enable_fallback,
    )

    sandbox_cfg = load_config(sandbox_config_path)
    effective_stdio = mcp_stdio
    if effective_stdio is None and mcp_server_url is None:
        effective_stdio = f"{sys.executable} {_DEFAULT_MBPP_SERVER}"

    last_error: Optional[Exception] = None
    solution: Optional[SolutionOutput] = None

    for target in candidates:
        budget = AgentBudget(
            max_iterations=min(max_iterations, MBPP_MAX_ITERATIONS),
            max_input_tokens=MBPP_MAX_INPUT_TOKENS,
            max_output_tokens=MBPP_MAX_OUTPUT_TOKENS,
            timeout_seconds=MBPP_TIMEOUT_SECONDS,
            max_tokens_per_step=target.max_tokens_per_step or 750,
        )
        try:
            with (
                LLMClient(
                    api_url=target.provider_url,
                    model_name=target.model_name,
                    env_file=env_file,
                ) as llm,
                SandboxExecutor(
                    config=sandbox_cfg,
                    mcp_stdio=effective_stdio,
                    mcp_server_url=mcp_server_url,
                ) as sandbox,
            ):
                system_prompt = build_mbpp_system_prompt(sandbox.generate_manual(compact=True))
                user_prompt = build_mbpp_user_prompt(task)
                orchestrator = AgentOrchestrator(llm_client=llm, sandbox=sandbox, budget=budget)
                solution = orchestrator.run(
                    task_id=str(task.task_id),
                    benchmark="mbpp",
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                )
            # If the agent ran steps normally (or solved it), stop falling back;
            # only fall back if provider initialization/quota failed before completing.
            if solution.iterations > 0 or solution.success:
                break
        except (ValueError, LLMClientError) as exc:
            last_error = exc
            continue

    if solution is None:
        raise RuntimeError(f"All configured model candidates failed. Last error: {last_error}")

    out_path = Path(output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(solution.model_dump_json(indent=2), encoding="utf-8")
    return solution


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entry point for ``python -m agent_mbpp``."""
    parser = argparse.ArgumentParser(description="Run Agent Smith on an MBPP task.")
    parser.add_argument("--task-file", required=True, help="Path to dumped MBPP task JSON")
    parser.add_argument("--output", required=True, help="Path to write SolutionOutput JSON")
    parser.add_argument("--model-name", default=None, help="Explicit LLM model identifier")
    parser.add_argument("--provider-url", default=None, help="Explicit base URL of LLM provider API")
    parser.add_argument(
        "--model",
        dest="model_alias",
        default=None,
        help="Model alias defined in models_config.json (defaults to default_mbpp)",
    )
    parser.add_argument(
        "--models-config", default=None, help="Path to models_config.json registry"
    )
    parser.add_argument(
        "--fallback",
        action="store_true",
        help="Enable automatic fallback across providers in models_config.json",
    )
    parser.add_argument("--env-file", default=None, help="Optional path to .env file with API keys")
    parser.add_argument(
        "--sandbox-config", default=None, help="Optional path to SandboxConfig JSON file"
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=MBPP_MAX_ITERATIONS,
        help=f"Max agent iterations (capped at {MBPP_MAX_ITERATIONS})",
    )
    mcp_group = parser.add_mutually_exclusive_group()
    mcp_group.add_argument("--mcp-stdio", default=None, help="Custom MCP stdio server command")
    mcp_group.add_argument("--mcp-server", default=None, help="Custom MCP streamable HTTP URL")
    args = parser.parse_args(argv)

    try:
        result = run_mbpp_agent(
            task_file=args.task_file,
            output_file=args.output,
            model_name=args.model_name,
            provider_url=args.provider_url,
            model_alias=args.model_alias,
            models_config_path=args.models_config,
            enable_fallback=args.fallback,
            env_file=args.env_file,
            sandbox_config_path=args.sandbox_config,
            max_iterations=args.max_iterations,
            mcp_stdio=args.mcp_stdio,
            mcp_server_url=args.mcp_server,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"MBPP agent failed: {exc}", file=sys.stderr)
        return 1

    status = "SOLVED" if result.success else f"FAILED ({result.error})"
    print(
        f"[MBPP #{result.task_id}] {status} | iterations={result.iterations} | "
        f"tokens={result.total_input_tokens}in/{result.total_output_tokens}out | "
        f"time={result.total_time_seconds}s"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
