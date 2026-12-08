"""Parent-side sandbox controller managing the isolated worker and MCP client.

Handles worker process lifecycle, hard timeouts (excluding external MCP tool I/O),
output truncation feedback, crash recovery, control-flow propagation, and
dynamic MCP tool discovery/documentation.
"""

from __future__ import annotations

import json
import os
import queue
import signal
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any, Callable, Dict, List, Optional

from .config import SandboxConfig
from .mcp_client import MCPClientManager

_WORKER_MODULE = "sandbox.worker"
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
_DEFAULT_MAX_OUTPUT_CHARS = 16_000


def _truncate_text(text: str, max_chars: int) -> str:
    """Truncate overly long output while keeping head/tail context and an explicit notice."""
    if len(text) <= max_chars:
        return text
    omitted = len(text) - max_chars
    head_len = int(max_chars * 0.7)
    tail_len = max_chars - head_len
    return (
        f"{text[:head_len]}\n"
        f"... [truncated: {omitted} characters omitted due to output size limit] ...\n"
        f"{text[-tail_len:]}"
    )


@dataclass
class ExecutionResult:
    """Structured outcome of a single sandbox code execution step."""

    stdout: str = ""
    stderr: str = ""
    error: Optional[str] = None
    final_answer: Optional[str] = None
    timed_out: bool = False
    worker_restarted: bool = False

    @property
    def ok(self) -> bool:
        """Return ``True`` if execution finished without errors or timeouts."""
        return self.error is None and not self.timed_out

    @property
    def is_final(self) -> bool:
        """Return ``True`` if the code invoked ``final_answer()``."""
        return self.final_answer is not None

    def to_observation(self) -> str:
        """Format the execution outcome into explicit LLM observation text."""
        parts: List[str] = []
        if self.stdout:
            parts.append(self.stdout.rstrip("\n"))
        if self.stderr:
            parts.append("[stderr]\n" + self.stderr.rstrip("\n"))
        if self.timed_out:
            parts.append(
                "[timeout] Execution exceeded the time limit and was killed. "
                "The output above is PARTIAL. All variables defined in previous "
                "steps have been lost."
            )
        if self.error:
            parts.append("[error]\n" + self.error.rstrip("\n"))
        if self.worker_restarted and not self.timed_out:
            parts.append("[note] The sandbox was restarted: previous variables are gone.")
        if self.final_answer is not None:
            parts.append("[final_answer]\n" + self.final_answer)
        return "\n".join(parts) if parts else "[no output]"


class SandboxExecutor:
    """Runs LLM-generated Python code in an isolated worker wrapping an MCP client."""

    def __init__(
        self,
        config: Optional[SandboxConfig] = None,
        mcp_stdio: Optional[str] = None,
        mcp_server_url: Optional[str] = None,
        mcp_tool_names: Optional[List[str]] = None,
        mcp_invoker: Optional[Callable[[str, Dict[str, Any]], Any]] = None,
        max_output_chars: int = _DEFAULT_MAX_OUTPUT_CHARS,
    ) -> None:
        self.config = config or SandboxConfig()
        self.mcp_stdio = mcp_stdio
        self.mcp_server_url = mcp_server_url
        self._custom_tool_names = list(mcp_tool_names) if mcp_tool_names is not None else None
        self._custom_invoker = mcp_invoker
        self.max_output_chars = max_output_chars

        self._mcp_client: Optional[MCPClientManager] = None
        self._proc: Optional[subprocess.Popen[str]] = None
        self._messages: "queue.Queue[Optional[Dict[str, Any]]]" = queue.Queue()
        self._stderr_file: Optional[IO[str]] = None

    @property
    def mcp_tool_names(self) -> List[str]:
        """Return the list of MCP callables injected into the sandbox namespace."""
        if self._custom_tool_names is not None:
            return self._custom_tool_names
        if self._mcp_client is not None:
            return self._mcp_client.exposed_callable_names
        return []

    def generate_manual(self, compact: bool = False) -> str:
        """Build the dynamic sandbox manual describing built-ins and connected MCP tools."""
        if compact:
            lines: List[str] = [
                "## Sandbox & Tools Manual",
                "Execute Python code in a stateful sandbox. Call `final_answer(answer: str)` when done.",
            ]
        else:
            lines = [
                "## Sandbox Environment Manual",
                (
                    "You execute Python code inside a stateful sandbox where variables persist "
                    "across steps unless a timeout or crash restarts the worker."
                ),
                f"- Authorized imports: {', '.join(self.config.authorized_imports)}",
                f"- Allowed filesystem directories: {', '.join(self.config.allowed_directories)}",
                f"- Execution timeout per step: {self.config.max_execution_time_seconds}s",
                "",
                "### Built-in Completion Function",
                "- `final_answer(answer: str)`",
                "  Call this function once you have the final solution string to finish the task.",
            ]

        if self._mcp_client is not None:
            mcp_doc = self._mcp_client.build_manual()
            if mcp_doc:
                lines.extend(["", mcp_doc])
        elif self.mcp_tool_names:
            lines.extend(["", "### Available MCP Tools"])
            for name in self.mcp_tool_names:
                lines.append(f"- `{name}(**kwargs)`")

        return "\n".join(lines)

    # -- lifecycle ---------------------------------------------------------

    def _ensure_mcp_connected(self) -> None:
        """Connect the MCP client if a stdio command or server URL was provided."""
        if self._mcp_client is not None:
            return
        if self.mcp_stdio or self.mcp_server_url:
            client = MCPClientManager(
                stdio_command=self.mcp_stdio,
                server_url=self.mcp_server_url,
            )
            client.connect()
            self._mcp_client = client

    def _spawn_worker(self) -> None:
        """Spawn the isolated Python worker process and send its initial configuration."""
        self._messages = queue.Queue()
        self._stderr_file = tempfile.TemporaryFile(mode="w+", encoding="utf-8")
        clean_env = {
            "PATH": os.environ.get("PATH", ""),
            "PYTHONIOENCODING": "utf-8",
            "PYTHONPATH": _PROJECT_ROOT,
        }
        self._proc = subprocess.Popen(
            [sys.executable, "-I", "-m", _WORKER_MODULE],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr_file,
            text=True,
            encoding="utf-8",
            bufsize=1,
            env=clean_env,
            start_new_session=True,
        )
        threading.Thread(
            target=self._read_stdout, args=(self._proc, self._messages), daemon=True
        ).start()

        assert self._proc.stdin is not None
        init_payload = {
            "type": "init",
            "config": self.config.model_dump(),
            "mcp_tools": self.mcp_tool_names,
        }
        self._proc.stdin.write(json.dumps(init_payload) + "\n")
        self._proc.stdin.flush()

    def start(self) -> None:
        """Initialize the MCP connection (if configured) and launch the sandbox worker."""
        self._ensure_mcp_connected()
        self._spawn_worker()

    @staticmethod
    def _read_stdout(
        proc: "subprocess.Popen[str]", out: "queue.Queue[Optional[Dict[str, Any]]]"
    ) -> None:
        """Background reader forwarding JSON lines from worker stdout into a queue."""
        assert proc.stdout is not None
        for line in proc.stdout:
            try:
                out.put(json.loads(line))
            except json.JSONDecodeError:
                continue
        out.put(None)

    def _kill_worker(self) -> None:
        """Terminate only the worker subprocess (preserving any active MCP session)."""
        proc, self._proc = self._proc, None
        if proc is None:
            return
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        proc.wait()
        for stream in (proc.stdin, proc.stdout):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass
        if self._stderr_file is not None:
            self._stderr_file.close()
            self._stderr_file = None

    def close(self) -> None:
        """Terminate the worker process group and close any connected MCP session."""
        self._kill_worker()
        mcp_client, self._mcp_client = self._mcp_client, None
        if mcp_client is not None:
            mcp_client.close()

    def __enter__(self) -> "SandboxExecutor":
        self.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # -- execution ---------------------------------------------------------

    def _handle_mcp_call(self, message: Dict[str, Any]) -> Dict[str, Any]:
        """Execute an MCP tool call on the host outside the sandbox timeout domain."""
        tool_name = message.get("tool", "")
        arguments = message.get("arguments") or {}

        invoker = self._custom_invoker or (
            self._mcp_client.invoke if self._mcp_client is not None else None
        )
        if invoker is None:
            return {
                "type": "mcp_result",
                "error": f"No MCP server connected; cannot call tool '{tool_name}'.",
            }
        try:
            output = invoker(tool_name, arguments)
            return {"type": "mcp_result", "result": output, "error": None}
        except BaseException as exc:  # noqa: BLE001
            return {"type": "mcp_result", "result": None, "error": f"{type(exc).__name__}: {exc}"}

    def run(self, code: str) -> ExecutionResult:
        """Execute ``code`` in the sandbox and return its :class:`ExecutionResult`.

        Time spent waiting on external MCP tool calls is excluded from the
        sandbox's ``max_execution_time_seconds`` budget. If the worker was killed
        by a previous timeout or crash, it is automatically respawned while
        preserving the connected MCP client session.
        """
        self._ensure_mcp_connected()
        restarted = False
        if self._proc is None or self._proc.poll() is not None:
            restarted = self._proc is not None
            self._kill_worker()
            self._spawn_worker()
        assert self._proc is not None and self._proc.stdin is not None

        result = ExecutionResult(worker_restarted=restarted)
        stdout_chunks: List[str] = []
        stderr_chunks: List[str] = []

        try:
            self._proc.stdin.write(json.dumps({"type": "run", "code": code}) + "\n")
            self._proc.stdin.flush()
        except (BrokenPipeError, OSError):
            result.error = "The sandbox process died before running the code."
            self._kill_worker()
            return result

        final: Optional[Dict[str, Any]] = None
        budget_seconds = float(self.config.max_execution_time_seconds)
        active_elapsed = 0.0
        turn_start = time.monotonic()

        try:
            while True:
                remaining = budget_seconds - (active_elapsed + (time.monotonic() - turn_start))
                try:
                    if remaining <= 0:
                        raise queue.Empty
                    message = self._messages.get(timeout=remaining)
                except queue.Empty:
                    result.timed_out = True
                    self._collect_pending(stdout_chunks, stderr_chunks)
                    self._kill_worker()
                    break

                if message is None:
                    result.error = self._describe_crash()
                    self._kill_worker()
                    break

                msg_type = message.get("type")
                if msg_type == "output":
                    target = stdout_chunks if message["stream"] == "stdout" else stderr_chunks
                    target.append(message["data"])
                elif msg_type == "mcp_call":
                    active_elapsed += time.monotonic() - turn_start
                    mcp_reply = self._handle_mcp_call(message)
                    try:
                        self._proc.stdin.write(json.dumps(mcp_reply) + "\n")
                        self._proc.stdin.flush()
                    except (BrokenPipeError, OSError):
                        result.error = "The sandbox worker died during an MCP tool call."
                        self._kill_worker()
                        break
                    turn_start = time.monotonic()
                elif msg_type == "result":
                    final = message
                    self._apply_outcome(result, message)
                    break
        except KeyboardInterrupt:
            self.close()
            raise

        result.stdout = _truncate_text("".join(stdout_chunks), self.max_output_chars)
        result.stderr = _truncate_text("".join(stderr_chunks), self.max_output_chars)
        self._raise_control_flow(final)
        return result

    def _collect_pending(self, stdout_chunks: List[str], stderr_chunks: List[str]) -> None:
        """Drain any buffered output lines emitted right before a timeout."""
        while True:
            try:
                message = self._messages.get_nowait()
            except queue.Empty:
                return
            if message and message.get("type") == "output":
                target = stdout_chunks if message["stream"] == "stdout" else stderr_chunks
                target.append(message["data"])

    @staticmethod
    def _apply_outcome(result: ExecutionResult, message: Dict[str, Any]) -> None:
        """Map a worker result payload onto ``ExecutionResult`` fields."""
        status = message.get("status")
        if status == "error":
            result.error = message.get("error")
        elif status == "final_answer":
            result.final_answer = message.get("answer")

    def _describe_crash(self) -> str:
        """Build a descriptive error message when the worker terminates unexpectedly."""
        code = self._proc.poll() if self._proc else None
        if self._proc is not None and code is None:
            try:
                code = self._proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                pass
        detail = ""
        if self._stderr_file is not None:
            self._stderr_file.seek(0)
            detail = self._stderr_file.read()[-500:]
        reason = f"exit code {code}"
        if code is not None and code < 0:
            reason = f"killed by signal {-code}"
        return f"The sandbox process terminated unexpectedly ({reason}). {detail}".strip()

    @staticmethod
    def _raise_control_flow(message: Optional[Dict[str, Any]]) -> None:
        """Propagate ``SystemExit`` and ``KeyboardInterrupt`` from worker to caller."""
        if not message or message.get("type") != "result":
            return
        if message["status"] == "system_exit":
            raise SystemExit(message.get("code", 0))
        if message["status"] == "keyboard_interrupt":
            raise KeyboardInterrupt
