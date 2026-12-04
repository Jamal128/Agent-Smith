"""MBPP Autonomous Code Agent CLI.

Usage example:
    uv run python -m agent_mbpp --task-file ../cache/mbpp_task.json \
        --output ../cache/mbpp_solution.json \
        --model-name "qwen/qwen3-235b-a22b-2507" \
        --provider-url "[https://openrouter.ai/api/v1](https://openrouter.ai/api/v1)"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from core.agent_loop import AgentBudget, AgentOrchestrator
from core.llm_client import LLMClient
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
    """Construct the MBPP system prompt combining protocol instructions, example, and MCP manual."""
    return f"""You are Agent Smith, an autonomous Python software engineer solving algorithmic coding tasks.

You operate in an iterative Thought -> Code -> Observation loop.
In EVERY turn, output a brief `Thought:` explaining your next step, followed by ONE executable Python block wrapped in ```python ... ``` and terminated with `<end_code>`.

CRITICAL CONSTRAINTS:
- Keep your `Thought:` very concise (1-3 sentences). You have a strict cumulative token budget across all steps.
- Always verify your solution with `run_tests(code=..., test_list=..., test_imports=...)` before submitting.
- Once all tests pass, call `final_answer(code)` passing ONLY the clean Python solution code (including any required imports, without test assertions or prints).
- Never fabricate an `Observation:` block; wait for real execution feedback.

{sandbox_manual}

### Example Reasoning Loop
Thought: I will define the candidate function, run the provided tests via `run_tests`, and inspect the output.
```python
candidate = '''
def square_num(n):
    return n * n
'''
res = run_tests(code=candidate, test_list=["assert square_num(3) == 9", "assert square_num(-2) == 4"])
print(res)
```
<end_code>
Observation:
{{"success": true, "output": "All 2/2 tests passed."}}
Thought: All assertions passed. I will now submit the clean function code with `final_answer`.
```python
final_answer(candidate.strip())
```
<end_code>"""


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
    model_name: str,
    provider_url: str,
    env_file: Optional[str] = None,
    sandbox_config_path: Optional[str] = None,
    max_iterations: int = MBPP_MAX_ITERATIONS,
    mcp_stdio: Optional[str] = None,
    mcp_server_url: Optional[str] = None,
) -> SolutionOutput:
    """Load an MBPP task, execute the autonomous agent loop, and write ``SolutionOutput`` JSON."""
    raw_task = json.loads(Path(task_file).read_text(encoding="utf-8"))
    task = MBPPTaskInput.model_validate(raw_task)

    sandbox_cfg = load_config(sandbox_config_path)
    effective_stdio = mcp_stdio
    if effective_stdio is None and mcp_server_url is None:
        effective_stdio = f"{sys.executable} {_DEFAULT_MBPP_SERVER}"

    budget = AgentBudget(
        max_iterations=min(max_iterations, MBPP_MAX_ITERATIONS),
        max_input_tokens=MBPP_MAX_INPUT_TOKENS,
        max_output_tokens=MBPP_MAX_OUTPUT_TOKENS,
        timeout_seconds=MBPP_TIMEOUT_SECONDS,
        max_tokens_per_step=750,
    )

    with (
        LLMClient(api_url=provider_url, model_name=model_name, env_file=env_file) as llm,
        SandboxExecutor(
            config=sandbox_cfg,
            mcp_stdio=effective_stdio,
            mcp_server_url=mcp_server_url,
        ) as sandbox,
    ):
        system_prompt = build_mbpp_system_prompt(sandbox.generate_manual())
        user_prompt = build_mbpp_user_prompt(task)
        orchestrator = AgentOrchestrator(llm_client=llm, sandbox=sandbox, budget=budget)
        solution = orchestrator.run(
            task_id=str(task.task_id),
            benchmark="mbpp",
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )

    out_path = Path(output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(solution.model_dump_json(indent=2), encoding="utf-8")
    return solution


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entry point for ``python -m agent_mbpp``."""
    parser = argparse.ArgumentParser(description="Run Agent Smith on an MBPP task.")
    parser.add_argument("--task-file", required=True, help="Path to dumped MBPP task JSON")
    parser.add_argument("--output", required=True, help="Path to write SolutionOutput JSON")
    parser.add_argument("--model-name", required=True, help="LLM model identifier")
    parser.add_argument("--provider-url", required=True, help="Base URL of LLM provider API")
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
