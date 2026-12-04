"""Isolated worker process for executing LLM-generated Python code.

Communicates with :class:`sandbox.executor.SandboxExecutor` over JSON lines:
- Parent -> Worker (stdin):
    ``{"type": "init", "config": {...}, "mcp_tools": ["tool_a", ...]}``
    ``{"type": "run", "code": "..."}``
    ``{"type": "mcp_result", "result": ..., "error": null}``
- Worker -> Parent (stdout):
    ``{"type": "output", "stream": "stdout" | "stderr", "data": "..."}``
    ``{"type": "mcp_call", "tool": "tool_a", "arguments": {...}}``
    ``{"type": "result", "status": "ok" | "error" | "final_answer" | "system_exit" | "keyboard_interrupt", ...}``
"""

from __future__ import annotations

import json
import sys
import traceback
from typing import Any, Callable, Dict, List, TextIO

from .security import apply_memory_limit, build_safe_builtins, install_audit_hook


class _FinalAnswerCalled(BaseException):
    """Internal control-flow signal raised when ``final_answer()`` is invoked."""

    def __init__(self, answer: str) -> None:
        self.answer = answer
        super().__init__(answer)


class _StreamForwarder:
    """File-like stream wrapper that forwards writes immediately as JSON messages."""

    def __init__(self, channel: TextIO, stream_name: str) -> None:
        self._channel = channel
        self._stream_name = stream_name

    def write(self, text: str) -> int:
        if text:
            _send(self._channel, {"type": "output", "stream": self._stream_name, "data": text})
        return len(text)

    def flush(self) -> None:
        pass


def _send(channel: TextIO, message: Dict[str, Any]) -> None:
    """Write a single JSON line to the parent protocol channel."""
    channel.write(json.dumps(message) + "\n")
    channel.flush()


def _format_user_traceback(exc: BaseException) -> str:
    """Format an exception traceback while hiding internal worker frames."""
    tb = exc.__traceback__
    if tb is not None and tb.tb_next is not None:
        tb = tb.tb_next
    return "".join(traceback.format_exception(type(exc), exc, tb))


def _final_answer(answer: Any) -> None:
    """Built-in sandbox function signaling task completion to the agent loop."""
    raise _FinalAnswerCalled("" if answer is None else str(answer))


def _make_mcp_proxy(
    tool_name: str, channel: TextIO, command_stream: TextIO
) -> Callable[..., Any]:
    """Create a Python callable that delegates an MCP tool call to the parent process."""

    def _proxy(*args: Any, **kwargs: Any) -> Any:
        if args:
            raise TypeError(
                f"{tool_name}() expects keyword arguments (e.g., {tool_name}(param=value))."
            )
        _send(channel, {"type": "mcp_call", "tool": tool_name, "arguments": kwargs})
        reply_line = command_stream.readline()
        if not reply_line:
            raise RuntimeError(f"Sandbox parent disconnected while waiting for '{tool_name}'.")
        reply = json.loads(reply_line)
        if reply.get("error"):
            raise RuntimeError(reply["error"])
        return reply.get("result")

    _proxy.__name__ = tool_name
    _proxy.__qualname__ = tool_name
    return _proxy


def _execute(code: str, namespace: Dict[str, Any]) -> Dict[str, Any]:
    """Compile and execute ``code`` inside the persistent sandbox ``namespace``."""
    try:
        compiled = compile(code, "<sandbox>", "exec")
    except SyntaxError as exc:
        return {"status": "error", "error": "".join(traceback.format_exception_only(type(exc), exc))}

    try:
        exec(compiled, namespace)  # noqa: S102 - isolated sandbox execution
    except _FinalAnswerCalled as exc:
        return {"status": "final_answer", "answer": exc.answer}
    except SystemExit as exc:
        return {"status": "system_exit", "code": exc.code if isinstance(exc.code, int) else 1}
    except KeyboardInterrupt:
        return {"status": "keyboard_interrupt"}
    except BaseException as exc:  # noqa: BLE001 - capture any user exception
        return {"status": "error", "error": _format_user_traceback(exc)}
    return {"status": "ok"}


def main() -> None:
    """Entry point for the sandbox worker subprocess."""
    channel = sys.stdout
    command_stream = sys.stdin
    sys.stdout = _StreamForwarder(
        channel, "stdout")  # type: ignore[assignment]
    sys.stderr = _StreamForwarder(
        channel, "stderr")  # type: ignore[assignment]

    first_line = command_stream.readline()
    if not first_line:
        return
    first_msg = json.loads(first_line)

    config: Dict[str, Any] = {}
    mcp_tools: List[str] = []
    pending_code: str | None = None

    if first_msg.get("type") == "init":
        config = first_msg.get("config") or {}
        mcp_tools = first_msg.get("mcp_tools") or []
    else:
        pending_code = first_msg.get("code")

    authorized_imports: List[str] = config.get("authorized_imports", [])
    allowed_directories: List[str] = config.get("allowed_directories", [])
    max_memory_mb: int = int(config.get("max_memory_mb", 512))

    safe_builtins = build_safe_builtins(authorized_imports, allowed_directories)
    namespace: Dict[str, Any] = {
        "__name__": "__sandbox__",
        "__builtins__": safe_builtins,
        "final_answer": _final_answer,
    }
    for tool_name in mcp_tools:
        namespace[tool_name] = _make_mcp_proxy(tool_name, channel, command_stream)

    # Apply OS limits and interpreter audit hooks right before accepting untrusted code
    apply_memory_limit(max_memory_mb)
    install_audit_hook(allowed_directories)

    if pending_code is not None:
        outcome = _execute(pending_code, namespace)
        _send(channel, {"type": "result", **outcome})

    for line in command_stream:
        request = json.loads(line)
        outcome = _execute(request["code"], namespace)
        _send(channel, {"type": "result", **outcome})


if __name__ == "__main__":
    main()