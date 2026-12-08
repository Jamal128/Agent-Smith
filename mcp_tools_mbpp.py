"""MCP tool server for the MBPP benchmark.

Placed at the repository root as required by the specification. Exposes the
mandatory ``run_tests(code, test_list)`` tool over ``stdio`` (default) or
``streamable-http`` transport.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from typing import List, Optional

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("mbpp-tools")


def _build_test_runner_script(
    code: str, test_list: List[str], test_imports: Optional[List[str]] = None
) -> str:
    """Assemble a standalone Python script that executes candidate code and assertions."""
    imports_block = "\n".join(test_imports or [])
    tests_json = json.dumps(test_list)
    code_json = json.dumps(code)
    imports_json = json.dumps(imports_block)

    return f"""
import json
import traceback

namespace = {{"__name__": "__mbpp_test__"}}
imports_src = {imports_json}
candidate_src = {code_json}
assertions = {tests_json}

try:
    if imports_src.strip():
        exec(compile(imports_src, "<test_imports>", "exec"), namespace)
    exec(compile(candidate_src, "<candidate_solution>", "exec"), namespace)
except BaseException:
    print(json.dumps({{
        "success": False,
        "output": "Error compiling or loading candidate code:\\n" + traceback.format_exc()
    }}))
    raise SystemExit(0)

passed = 0
for idx, assertion in enumerate(assertions, start=1):
    try:
        exec(compile(assertion, f"<test_{{idx}}>", "exec"), namespace)
        passed += 1
    except AssertionError as exc:
        detail = f" ({{exc}})" if str(exc) else ""
        print(json.dumps({{
            "success": False,
            "output": f"Test {{idx}}/{{len(assertions)}} failed: {{assertion}}{{detail}}"
        }}))
        raise SystemExit(0)
    except BaseException:
        print(json.dumps({{
            "success": False,
            "output": f"Runtime error on test {{idx}}/{{len(assertions)}} ({{assertion}}):\\n" + traceback.format_exc()
        }}))
        raise SystemExit(0)

print(json.dumps({{
    "success": True,
    "output": f"All {{passed}}/{{len(assertions)}} tests passed."
}}))
"""


@mcp.tool()
def run_tests(
    code: str,
    test_list: List[str],
    test_imports: Optional[List[str]] = None,
) -> str:
    """Run a candidate Python solution against the given test assertions.

    Args:
        code: Complete Python source code defining the candidate function.
        test_list: List of Python ``assert`` statements to validate ``code``.
        test_imports: Optional list of import statements needed by the tests.

    Returns:
        A JSON string with ``{"success": bool, "output": str}``.
    """
    if not code or not code.strip():
        return json.dumps({"success": False, "output": "Candidate code is empty."})

    runner_script = _build_test_runner_script(code, test_list, test_imports)
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", runner_script],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=10,
        )
    except subprocess.TimeoutExpired:
        return json.dumps(
            {
                "success": False,
                "output": "Test execution timed out after 10 seconds (possible infinite loop).",
            }
        )
    except OSError as exc:
        return json.dumps({"success": False, "output": f"Failed to run test process: {exc}"})

    stdout_lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    if stdout_lines:
        last_line = stdout_lines[-1]
        try:
            payload = json.loads(last_line)
            if isinstance(payload, dict) and "success" in payload and "output" in payload:
                extra_stdout = "\n".join(stdout_lines[:-1])
                if extra_stdout:
                    payload["output"] = f"{payload['output']}\n[stdout]\n{extra_stdout}"
                return json.dumps(payload)
        except json.JSONDecodeError:
            pass

    stderr_text = proc.stderr.strip()
    return json.dumps(
        {
            "success": False,
            "output": stderr_text or proc.stdout.strip() or f"Process exited with code {proc.returncode}.",
        }
    )


def main() -> None:
    """CLI entry point for starting the MBPP MCP server."""
    parser = argparse.ArgumentParser(description="MBPP MCP Tools Server")
    parser.add_argument(
        "--transport",
        choices=["stdio", "streamable-http"],
        default="stdio",
        help="MCP transport protocol (default: stdio)",
    )
    parser.add_argument("--host", default="127.0.0.1", help="HTTP host (streamable-http only)")
    parser.add_argument("--port", type=int, default=8001, help="HTTP port (streamable-http only)")
    args = parser.parse_args()

    if args.transport == "streamable-http":
        mcp.settings.host = args.host
        mcp.settings.port = args.port
        mcp.run(transport="streamable-http")
    else:
        mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
