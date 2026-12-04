"""MCP tool server for the SWE-bench benchmark.

Placed at the repository root as required by the specification. Implements all
nine mandatory file system, code search, and execution tools, supporting both:
1. Standalone local mode (using ``TESTBED_PATH`` set by the evaluation harness).
2. Host-to-Docker bridge mode (when ``SWEBENCH_CONTAINER`` is set by ``agent_swebench``).
"""

from __future__ import annotations

import argparse
import ast
import fnmatch
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("swebench-tools")

_MAX_OUTPUT_CHARS = 16_000
_IGNORED_DIRS = {".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".tox", "node_modules"}


def _get_testbed_path() -> str:
    """Return the repository root path from ``TESTBED_PATH`` (defaults to ``/testbed``)."""
    return os.environ.get("TESTBED_PATH") or "/testbed"


def _get_container_name() -> Optional[str]:
    """Return the active Docker container name if running in Docker bridge mode."""
    val = os.environ.get("SWEBENCH_CONTAINER", "").strip()
    return val or None


def _resolve_repo_path(filepath: str, testbed: str) -> str:
    """Normalize a relative or ``/testbed``-prefixed path against ``testbed``."""
    raw = (filepath or ".").strip()
    if raw == "/testbed":
        return testbed
    if raw.startswith("/testbed/") and testbed != "/testbed":
        rel = raw[len("/testbed/") :]
        return os.path.normpath(os.path.join(testbed, rel))
    if os.path.isabs(raw):
        return os.path.normpath(raw)
    return os.path.normpath(os.path.join(testbed, raw))


def _truncate(text: str, limit: int = _MAX_OUTPUT_CHARS) -> str:
    """Truncate oversized tool output with an explicit notice."""
    if len(text) <= limit:
        return text
    omitted = len(text) - limit
    return f"{text[:limit]}\n... [truncated: {omitted} characters omitted due to size limit]"


def _run_in_container_python(
    container: str, script: str, payload: Dict[str, Any], timeout: int = 60
) -> Tuple[int, str, str]:
    """Execute a self-contained Python helper inside ``container`` with JSON stdin."""
    proc = subprocess.run(
        ["docker", "exec", "-i", container, "python3", "-c", script],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    return proc.returncode, proc.stdout, proc.stderr


def _run_shell(command: str, workdir: str, timeout: int = 120) -> Tuple[int, str, str]:
    """Run a bash command either inside ``SWEBENCH_CONTAINER`` or locally in ``workdir``."""
    container = _get_container_name()
    if container:
        cmd = ["docker", "exec", "-w", workdir, container, "bash", "-lc", command]
    else:
        cmd = ["bash", "-lc", command]

    try:
        proc = subprocess.run(
            cmd,
            cwd=None if container else workdir,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        return proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        return -1, out, f"{err}\n[timeout] Command exceeded {timeout}s limit.".strip()


# -- V.5.1 File System Tools -----------------------------------------------


@mcp.tool()
def read_file(filepath: str, start_line: int = 1, end_line: Optional[int] = None) -> str:
    """Read the content of a file with ``cat -n`` style line numbers.

    Args:
        filepath: Path to the file (relative to repository root or absolute).
        start_line: 1-indexed first line to read (defaults to 1).
        end_line: 1-indexed last line to read inclusive (defaults to 250 lines from start).

    Returns:
        Formatted lines as ``<line_number>: <line_content>`` or an error description.
    """
    testbed = _get_testbed_path()
    target = _resolve_repo_path(filepath, testbed)
    start = max(1, int(start_line))
    effective_end = int(end_line) if end_line is not None else start + 249

    container = _get_container_name()
    if container:
        helper = """
import json, os, sys
req = json.load(sys.stdin)
path, start, end = req["path"], req["start"], req["end"]
if not os.path.isfile(path):
    print(json.dumps({"error": f"File not found: {path}"}))
    sys.exit(0)
with open(path, "r", encoding="utf-8", errors="replace") as f:
    lines = f.read().splitlines()
total = len(lines)
sliced = lines[start - 1 : min(end, total)]
formatted = [f"{idx}: {line}" for idx, line in enumerate(sliced, start=start)]
print(json.dumps({"lines": formatted, "total": total}))
"""
        rc, out, err = _run_in_container_python(
            container, helper, {"path": target, "start": start, "end": effective_end}
        )
        if rc != 0:
            return f"Error reading '{target}': {err.strip()}"
        data = json.loads(out)
        if "error" in data:
            return data["error"]
        body = "\n".join(data["lines"])
        if effective_end < data["total"]:
            body += f"\n... [showing lines {start}-{effective_end} of {data['total']}]"
        return _truncate(body) if body else f"[empty file: {target}]"

    path_obj = Path(target)
    if not path_obj.is_file():
        return f"File not found: {target}"
    lines = path_obj.read_text(encoding="utf-8", errors="replace").splitlines()
    total = len(lines)
    sliced = lines[start - 1 : min(effective_end, total)]
    formatted = [f"{idx}: {line}" for idx, line in enumerate(sliced, start=start)]
    body = "\n".join(formatted)
    if effective_end < total:
        body += f"\n... [showing lines {start}-{effective_end} of {total}]"
    return _truncate(body) if body else f"[empty file: {target}]"


@mcp.tool()
def edit_file(filepath: str, old_str: str, new_str: str) -> str:
    """Replace an exact string in a file with a new string and verify Python syntax.

    Args:
        filepath: Path to the target file.
        old_str: Exact existing substring to replace (must match uniquely).
        new_str: Replacement text.

    Returns:
        Confirmation message (including any syntax error detected after editing).
    """
    testbed = _get_testbed_path()
    target = _resolve_repo_path(filepath, testbed)

    if not old_str:
        return "Error: 'old_str' cannot be empty."

    container = _get_container_name()
    if container:
        helper = """
import ast, json, os, sys
req = json.load(sys.stdin)
path, old_s, new_s = req["path"], req["old_str"], req["new_str"]
if not os.path.isfile(path):
    print(json.dumps({"msg": f"File not found: {path}"}))
    sys.exit(0)
with open(path, "r", encoding="utf-8") as f:
    content = f.read()
count = content.count(old_s)
if count == 0:
    print(json.dumps({"msg": f"Error: 'old_str' was not found in {path}. Verify exact indentation and line content with read_file()."}))
    sys.exit(0)
if count > 1:
    print(json.dumps({"msg": f"Error: 'old_str' matched {count} locations in {path}. Include more surrounding context lines to make the match unique."}))
    sys.exit(0)
updated = content.replace(old_s, new_s, 1)
with open(path, "w", encoding="utf-8") as f:
    f.write(updated)
syntax_warn = ""
if path.endswith(".py"):
    try:
        ast.parse(updated, filename=path)
    except SyntaxError as exc:
        syntax_warn = f"\\n[syntax_error] Edit introduced a SyntaxError at line {exc.lineno}, col {exc.offset}: {exc.msg}"
print(json.dumps({"msg": f"Successfully edited {path}.{syntax_warn}"}))
"""
        rc, out, err = _run_in_container_python(
            container, helper, {"path": target, "old_str": old_str, "new_str": new_str}
        )
        if rc != 0:
            return f"Error editing '{target}': {err.strip()}"
        return json.loads(out)["msg"]

    path_obj = Path(target)
    if not path_obj.is_file():
        return f"File not found: {target}"
    content = path_obj.read_text(encoding="utf-8")
    count = content.count(old_str)
    if count == 0:
        return (
            f"Error: 'old_str' was not found in {target}. "
            "Verify exact indentation and line content with read_file()."
        )
    if count > 1:
        return (
            f"Error: 'old_str' matched {count} locations in {target}. "
            "Include more surrounding context lines to make the match unique."
        )
    updated = content.replace(old_str, new_str, 1)
    path_obj.write_text(updated, encoding="utf-8")

    syntax_warn = ""
    if target.endswith(".py"):
        try:
            ast.parse(updated, filename=target)
        except SyntaxError as exc:
            syntax_warn = (
                f"\n[syntax_error] Edit introduced a SyntaxError at line {exc.lineno}, "
                f"col {exc.offset}: {exc.msg}"
            )
    return f"Successfully edited {target}.{syntax_warn}"


@mcp.tool()
def list_files(directory: str = ".", pattern: str = "*") -> str:
    """List files in a directory matching a glob pattern.

    Args:
        directory: Directory path to inspect (defaults to repository root).
        pattern: Filename glob pattern such as ``"*.py"`` or ``"*test*"`` (defaults to ``"*"``).

    Returns:
        Newline-separated list of matching file paths.
    """
    testbed = _get_testbed_path()
    root_dir = _resolve_repo_path(directory, testbed)
    glob_pat = pattern or "*"

    container = _get_container_name()
    if container:
        helper = """
import fnmatch, json, os, sys
req = json.load(sys.stdin)
root, pat = req["root"], req["pattern"]
ignored = {".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".tox", "node_modules"}
if not os.path.isdir(root):
    print(json.dumps({"error": f"Directory not found: {root}"}))
    sys.exit(0)
matches = []
for dirpath, dirnames, filenames in os.walk(root):
    dirnames[:] = sorted(d for d in dirnames if d not in ignored)
    for fname in sorted(filenames):
        full = os.path.join(dirpath, fname)
        rel = os.path.relpath(full, root)
        if fnmatch.fnmatch(fname, pat) or fnmatch.fnmatch(rel, pat):
            matches.append(full)
print(json.dumps({"matches": matches}))
"""
        rc, out, err = _run_in_container_python(
            container, helper, {"root": root_dir, "pattern": glob_pat}
        )
        if rc != 0:
            return f"Error listing files in '{root_dir}': {err.strip()}"
        data = json.loads(out)
        if "error" in data:
            return data["error"]
        matches = data["matches"]
        return _truncate("\n".join(matches)) if matches else f"No files matching '{glob_pat}' in {root_dir}."

    root_path = Path(root_dir)
    if not root_path.is_dir():
        return f"Directory not found: {root_dir}"
    matches = []
    for dirpath, dirnames, filenames in os.walk(root_path):
        dirnames[:] = sorted(d for d in dirnames if d not in _IGNORED_DIRS)
        for fname in sorted(filenames):
            full = os.path.join(dirpath, fname)
            rel = os.path.relpath(full, root_dir)
            if fnmatch.fnmatch(fname, glob_pat) or fnmatch.fnmatch(rel, glob_pat):
                matches.append(full)
    return _truncate("\n".join(matches)) if matches else f"No files matching '{glob_pat}' in {root_dir}."


# -- V.5.2 Code Search Tools -----------------------------------------------


def _search_repo_regex(regex_pattern: str, file_pattern: str = "*.py") -> str:
    """Search repository files with a regex and format hits as ``/abs/path:<line> <content>``."""
    testbed = _get_testbed_path()
    fpat = file_pattern or "*"
    container = _get_container_name()

    if container:
        helper = """
import fnmatch, json, os, re, sys
req = json.load(sys.stdin)
root, pat, fpat = req["root"], req["pattern"], req["file_pattern"]
ignored = {".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".tox", "node_modules"}
try:
    rx = re.compile(pat)
except re.error as exc:
    print(json.dumps({"error": f"Invalid regex pattern '{pat}': {exc}"}))
    sys.exit(0)
hits = []
for dirpath, dirnames, filenames in os.walk(root):
    dirnames[:] = sorted(d for d in dirnames if d not in ignored)
    for fname in sorted(filenames):
        full = os.path.join(dirpath, fname)
        rel = os.path.relpath(full, root)
        if not (fnmatch.fnmatch(fname, fpat) or fnmatch.fnmatch(rel, fpat)):
            continue
        try:
            with open(full, "r", encoding="utf-8", errors="ignore") as f:
                for lineno, line in enumerate(f, start=1):
                    if rx.search(line):
                        hits.append(f"{full}:{lineno} {line.rstrip()}")
                        if len(hits) >= 200:
                            break
        except OSError:
            continue
        if len(hits) >= 200:
            break
print(json.dumps({"hits": hits}))
"""
        rc, out, err = _run_in_container_python(
            container,
            helper,
            {"root": testbed, "pattern": regex_pattern, "file_pattern": fpat},
        )
        if rc != 0:
            return f"Search error: {err.strip()}"
        data = json.loads(out)
        if "error" in data:
            return data["error"]
        hits = data["hits"]
        return _truncate("\n".join(hits)) if hits else f"No matches found for pattern '{regex_pattern}'."

    try:
        rx = re.compile(regex_pattern)
    except re.error as exc:
        return f"Invalid regex pattern '{regex_pattern}': {exc}"

    hits = []
    for dirpath, dirnames, filenames in os.walk(testbed):
        dirnames[:] = sorted(d for d in dirnames if d not in _IGNORED_DIRS)
        for fname in sorted(filenames):
            full = os.path.abspath(os.path.join(dirpath, fname))
            rel = os.path.relpath(full, testbed)
            if not (fnmatch.fnmatch(fname, fpat) or fnmatch.fnmatch(rel, fpat)):
                continue
            try:
                with open(full, "r", encoding="utf-8", errors="ignore") as f:
                    for lineno, line in enumerate(f, start=1):
                        if rx.search(line):
                            hits.append(f"{full}:{lineno} {line.rstrip()}")
                            if len(hits) >= 200:
                                break
            except OSError:
                continue
            if len(hits) >= 200:
                break
    return _truncate("\n".join(hits)) if hits else f"No matches found for pattern '{regex_pattern}'."


@mcp.tool()
def search_code(pattern: str, file_pattern: str = "*") -> str:
    """Perform a grep-like regex search across the repository.

    Args:
        pattern: Regular expression or literal text to search for.
        file_pattern: Glob pattern filtering target files (e.g., ``"*.py"``).

    Returns:
        Matches formatted as ``/absolute/path_to_file.py:<line_number> <line_content>``.
    """
    return _search_repo_regex(pattern, file_pattern=file_pattern)


@mcp.tool()
def search_function_or_class_definition_in_code(name: str) -> str:
    """Find the definition of a function or class in Python source files.

    Args:
        name: Exact identifier of the function or class to locate.

    Returns:
        Definitions formatted as ``/absolute/path_to_file.py:<line_number> <line_content>``.
    """
    clean_name = name.strip()
    if not clean_name:
        return "Error: 'name' must not be empty."
    regex = rf"^\s*(?:async\s+def|def|class)\s+{re.escape(clean_name)}\b"
    return _search_repo_regex(regex, file_pattern="*.py")


@mcp.tool()
def find_references(name: str, filepath: str = "", line: Optional[int] = None) -> str:
    """Find all usages of a symbol (function, class, or variable) across the repository.

    Args:
        name: Symbol name to search for.
        filepath: Optional file path context where the symbol appears.
        line: Optional 1-indexed line number in ``filepath``.

    Returns:
        Usages formatted as ``/absolute/path_to_file.py:<line_number> <line_content>``.
    """
    _ = (filepath, line)  # Accepted as optional context per tool specification
    clean_name = name.strip()
    if not clean_name:
        return "Error: 'name' must not be empty."
    regex = rf"\b{re.escape(clean_name)}\b"
    return _search_repo_regex(regex, file_pattern="*.py")


# -- V.5.3 Execution Tools -------------------------------------------------


@mcp.tool()
def run_tests() -> str:
    """Execute the task's evaluation test script inside the testbed environment.

    Returns:
        Combined exit code, stdout, and stderr from the test run.
    """
    testbed = _get_testbed_path()
    eval_script = os.environ.get("SWEBENCH_EVAL_SCRIPT", "").strip()
    if not eval_script:
        script_file = os.environ.get("SWEBENCH_EVAL_SCRIPT_FILE", "").strip()
        if script_file and os.path.isfile(script_file):
            eval_script = Path(script_file).read_text(encoding="utf-8")

    if not eval_script:
        eval_script = "pytest -q"

    rc, out, err = _run_shell(eval_script, workdir=testbed, timeout=300)
    parts = [f"Exit code: {rc}"]
    if out.strip():
        parts.append(f"[stdout]\n{out.strip()}")
    if err.strip():
        parts.append(f"[stderr]\n{err.strip()}")
    return _truncate("\n".join(parts))


@mcp.tool()
def get_patch() -> str:
    """Retrieve the unified git diff of all changes made to the repository.

    Uses ``git -c core.fileMode=false diff`` as required by the benchmark specification.

    Returns:
        Unified diff string (empty string if no tracked files were modified).
    """
    testbed = _get_testbed_path()
    rc, out, err = _run_shell("git -c core.fileMode=false diff", workdir=testbed, timeout=30)
    if rc != 0 and not out:
        return f"Error generating git diff (exit {rc}): {err.strip()}"
    return out


@mcp.tool()
def run_command(command: str, workdir: Optional[str] = None) -> str:
    """Execute a shell command in the specified working directory.

    Args:
        command: Shell command string to execute.
        workdir: Working directory (defaults to repository root ``TESTBED_PATH``).

    Returns:
        Formatted string containing exit code, stdout, and stderr.
    """
    testbed = _get_testbed_path()
    target_dir = _resolve_repo_path(workdir, testbed) if workdir else testbed
    rc, out, err = _run_shell(command, workdir=target_dir, timeout=120)
    parts = [f"Exit code: {rc}"]
    if out.strip():
        parts.append(f"[stdout]\n{out.strip()}")
    if err.strip():
        parts.append(f"[stderr]\n{err.strip()}")
    return _truncate("\n".join(parts))


def main() -> None:
    """CLI entry point for starting the SWE-bench MCP server."""
    parser = argparse.ArgumentParser(description="SWE-bench MCP Tools Server")
    parser.add_argument(
        "--transport",
        choices=["stdio", "streamable-http"],
        default="stdio",
        help="MCP transport protocol (default: stdio)",
    )
    parser.add_argument("--host", default="127.0.0.1", help="HTTP host (streamable-http only)")
    parser.add_argument("--port", type=int, default=8002, help="HTTP port (streamable-http only)")
    args = parser.parse_args()

    if args.transport == "streamable-http":
        mcp.settings.host = args.host
        mcp.settings.port = args.port
        mcp.run(transport="streamable-http")
    else:
        mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
