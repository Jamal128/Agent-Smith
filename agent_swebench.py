"""SWE-bench Autonomous Code Agent CLI.

Usage examples:
    # Standard evaluation mode (explicit model + provider URL):
    uv run python -m agent_swebench --task-file cache/swebench_task.json \
        --output cache/swebench_solution.json \
        --model-name "qwen/qwen3-coder:free" \
        --provider-url "https://openrouter.ai/api/v1"

    # Using a configured alias from models_config.json (with optional fallback):
    uv run python -m agent_swebench --task-file cache/swebench_task.json \
        --output cache/swebench_solution.json --model gemini-2.5-flash --fallback
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import List, Optional

from core.agent_loop import AgentBudget, AgentOrchestrator
from core.docker_manager import DockerContainerManager
from core.llm_client import LLMClient, LLMClientError
from core.models_config import resolve_model_candidates
from core.schemas import SolutionOutput, SWEBenchTaskInput
from sandbox.config import load_config
from sandbox.executor import SandboxExecutor

_DEFAULT_SWEBENCH_SERVER = str(Path(__file__).resolve().with_name("mcp_tools_swebench.py"))

# Hard limits defined in Section VI.1.2 (with safety margin before 900s SIGKILL)
SWEBENCH_MAX_ITERATIONS = 30
SWEBENCH_MAX_INPUT_TOKENS = 300_000
SWEBENCH_MAX_OUTPUT_TOKENS = 10_000
SWEBENCH_TIMEOUT_SECONDS = 870.0


def build_swebench_system_prompt(sandbox_manual: str, include_examples: bool = True) -> str:
    """Construct the SWE-bench system prompt with engineering workflow, optional example, and MCP manual."""
    base_prompt = """You are Agent Smith, an autonomous senior software engineer resolving real-world GitHub issues in Python repositories.

You operate in an iterative Thought -> Code -> Observation loop.
In EVERY turn, output a concise `Thought:` explaining your hypothesis or action, followed by ONE executable Python block wrapped in ```python ... ``` and terminated with `<end_code>`.

ENGINEERING WORKFLOW & RULES:
1. Locate relevant files and symbols using `search_code`, `search_function_or_class_definition_in_code`, `find_references`, and `list_files`.
2. Inspect target code carefully with `read_file(filepath=..., start_line=..., end_line=...)` before making any edits.
3. Reproduce the bug or run existing tests early with `run_tests()` or `run_command(...)`.
4. Apply minimal, surgical fixes with `edit_file(filepath=..., old_str=..., new_str=...)`. If `edit_file` reports a syntax error, fix it immediately.
5. Re-run `run_tests()` to verify the fix passes and introduces no regressions.
6. Inspect your diff via `patch = get_patch()` to verify cleanliness, then submit with `final_answer(get_patch())`.
- Never fabricate an `Observation:` block; always wait for real execution feedback.
- Keep `Thought:` focused and concise so output tokens are spent on clean code and edits.

__SANDBOX_MANUAL__"""

    example_block = """

### Example Reasoning Loop
Thought: I will search for the `parse_config` function to inspect how empty values are handled.
```python
hits = search_function_or_class_definition_in_code(name="parse_config")
print(hits)
```
<end_code>
Observation:
/testbed/pkg/config.py:42 def parse_config(raw: str) -> dict:
Thought: Let's read lines 35 to 75 of `/testbed/pkg/config.py` to examine the implementation.
```python
print(read_file(filepath="/testbed/pkg/config.py", start_line=35, end_line=75))
```
<end_code>
Observation:
42: def parse_config(raw: str) -> dict:
43:     if not raw:
44:         return None
Thought: Returning `None` instead of `{}` causes the reported TypeError. I will patch it with `edit_file` and run `run_tests()`.
```python
print(edit_file(
    filepath="/testbed/pkg/config.py",
    old_str="    if not raw:\n        return None",
    new_str="    if not raw:\n        return {}",
))
print(run_tests())
```
<end_code>
Observation:
Successfully edited /testbed/pkg/config.py.
Exit code: 0
Thought: All tests pass. Let's inspect the diff and submit it with `final_answer(get_patch())`.
```python
patch = get_patch()
print(patch)
final_answer(patch)
```
<end_code>"""

    full = base_prompt + (example_block if include_examples else "")
    return full.replace("__SANDBOX_MANUAL__", sandbox_manual)


def build_swebench_user_prompt(task: SWEBenchTaskInput) -> str:
    """Render a :class:`SWEBenchTaskInput` into the initial issue-solving prompt."""
    parts = [
        f"Resolve SWE-bench Issue: `{task.instance_id}`",
        f"Repository: `{task.repo}`" if task.repo else "",
        f"\n### Problem Statement\n{task.problem_statement.strip()}",
    ]
    if task.hints_text and task.hints_text.strip():
        parts.append(f"\n### Additional Hints\n{task.hints_text.strip()}")
    parts.append(
        "\nExplore the repository at `/testbed`, reproduce and fix the issue, verify with "
        "`run_tests()`, and finish by calling `final_answer(get_patch())`."
    )
    return "\n".join(p for p in parts if p)


def run_swebench_agent(
    task_file: str | Path,
    output_file: str | Path,
    model_name: Optional[str] = None,
    provider_url: Optional[str] = None,
    model_alias: Optional[str] = None,
    models_config_path: Optional[str] = None,
    enable_fallback: bool = False,
    env_file: Optional[str] = None,
    sandbox_config_path: Optional[str] = None,
    max_iterations: int = SWEBENCH_MAX_ITERATIONS,
    mcp_stdio: Optional[str] = None,
    mcp_server_url: Optional[str] = None,
    include_examples: bool = True
) -> SolutionOutput:
    """Load a SWE-bench task, start its Docker container, run the agent loop, and save output."""
    raw_task = json.loads(Path(task_file).read_text(encoding="utf-8"))
    task = SWEBenchTaskInput.model_validate(raw_task)

    candidates = resolve_model_candidates(
        benchmark="swebench",
        model_name=model_name,
        provider_url=provider_url,
        model_alias=model_alias,
        models_config_path=models_config_path,
        enable_fallback=enable_fallback,
    )

    sandbox_cfg = load_config(sandbox_config_path)
    effective_stdio = mcp_stdio
    if effective_stdio is None and mcp_server_url is None:
        effective_stdio = f"{sys.executable} {_DEFAULT_SWEBENCH_SERVER}"

    last_error: Optional[Exception] = None
    solution: Optional[SolutionOutput] = None

    with DockerContainerManager(
        docker_image=task.docker_image, instance_id=task.instance_id
    ) as docker_mgr:
        os.environ["SWEBENCH_CONTAINER"] = docker_mgr.container_name
        os.environ["TESTBED_PATH"] = "/testbed"
        os.environ["SWEBENCH_EVAL_SCRIPT"] = task.eval_script

        try:
            for target in candidates:
                budget = AgentBudget(
                    max_iterations=min(max_iterations, SWEBENCH_MAX_ITERATIONS),
                    max_input_tokens=SWEBENCH_MAX_INPUT_TOKENS,
                    max_output_tokens=SWEBENCH_MAX_OUTPUT_TOKENS,
                    timeout_seconds=SWEBENCH_TIMEOUT_SECONDS,
                    max_tokens_per_step=target.max_tokens_per_step or 1_200,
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
                        system_prompt = build_swebench_system_prompt(sandbox.generate_manual(), include_examples=include_examples)
                        user_prompt = build_swebench_user_prompt(task)
                        orchestrator = AgentOrchestrator(
                            llm_client=llm, sandbox=sandbox, budget=budget
                        )
                        solution = orchestrator.run(
                            task_id=task.instance_id,
                            benchmark="swebench",
                            system_prompt=system_prompt,
                            user_prompt=user_prompt,
                        )
                    if solution.iterations > 0 or solution.success:
                        break
                except (ValueError, LLMClientError) as exc:
                    last_error = exc
                    continue
        finally:
            for key in ("SWEBENCH_CONTAINER", "SWEBENCH_EVAL_SCRIPT"):
                os.environ.pop(key, None)

    if solution is None:
        raise RuntimeError(f"All configured model candidates failed. Last error: {last_error}")

    out_path = Path(output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(solution.model_dump_json(indent=2), encoding="utf-8")
    return solution


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entry point for ``python -m agent_swebench``."""
    parser = argparse.ArgumentParser(description="Run Agent Smith on a SWE-bench task.")
    parser.add_argument("--task-file", required=True, help="Path to dumped SWE-bench task JSON")
    parser.add_argument("--output", required=True, help="Path to write SolutionOutput JSON")
    parser.add_argument("--model-name", default=None, help="Explicit LLM model identifier")
    parser.add_argument("--provider-url", default=None, help="Explicit base URL of LLM provider API")
    parser.add_argument(
        "--model",
        dest="model_alias",
        default=None,
        help="Model alias defined in models_config.json (defaults to default_swebench)",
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
        default=SWEBENCH_MAX_ITERATIONS,
        help=f"Max agent iterations (capped at {SWEBENCH_MAX_ITERATIONS})",
    )
    parser.add_argument("--no-examples", action="store_true", help="Disable example reasoning loop in system prompt")
    mcp_group = parser.add_mutually_exclusive_group()
    mcp_group.add_argument("--mcp-stdio", default=None, help="Custom MCP stdio server command")
    mcp_group.add_argument("--mcp-server", default=None, help="Custom MCP streamable HTTP URL")
    args = parser.parse_args(argv)

    try:
        result = run_swebench_agent(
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
            include_examples=not args.no_examples,
            mcp_stdio=args.mcp_stdio,
            mcp_server_url=args.mcp_server,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"SWE-bench agent failed: {exc}", file=sys.stderr)
        return 1

    status = "SOLVED" if result.success else f"FAILED ({result.error})"
    print(
        f"[SWE-bench {result.task_id}] {status} | iterations={result.iterations} | "
        f"tokens={result.total_input_tokens}in/{result.total_output_tokens}out | "
        f"time={result.total_time_seconds}s"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
