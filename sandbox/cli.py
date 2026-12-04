"""Interactive sandbox CLI: ``uv run sandbox [options] [config.json]``.

Supports connecting external MCP servers via ``--mcp-stdio`` or ``--mcp-server``
and provides a persistent Python REPL governed by sandbox security rules.
"""

from __future__ import annotations

import argparse
import codeop
import sys
from typing import List, Optional

from .config import load_config
from .executor import SandboxExecutor


def _read_entry() -> Optional[str]:
    """Read one complete Python statement or block from stdin.

    Returns:
        Source code string to execute, or ``None`` on ``exit`` or EOF (Ctrl+D).
    """
    lines: List[str] = []
    prompt = ">>> "
    while True:
        try:
            line = input(prompt)
        except EOFError:
            print()
            return None
        if not lines and line.strip() == "exit":
            return None
        lines.append(line)
        source = "\n".join(lines)
        try:
            if codeop.compile_command(source, "<sandbox>", "exec") is not None:
                return source
        except (SyntaxError, ValueError, OverflowError):
            return source
        if len(lines) > 1 and line.strip() == "":
            return source
        prompt = "... "


def main(argv: Optional[List[str]] = None) -> int:
    """Entry point for the interactive sandbox CLI."""
    parser = argparse.ArgumentParser(
        prog="sandbox",
        description="Interactive sandbox REPL with optional MCP server integration.",
    )
    parser.add_argument("config", nargs="?", help="Path to a sandbox JSON configuration file")
    mcp_group = parser.add_mutually_exclusive_group()
    mcp_group.add_argument(
        "--mcp-stdio",
        dest="mcp_stdio",
        help='Command to launch an MCP server over stdio (e.g., "python mcp_tools_mbpp.py")',
    )
    mcp_group.add_argument(
        "--mcp-server",
        dest="mcp_server",
        help="URL of a streamable HTTP MCP server",
    )
    parser.add_argument(
        "--show-manual",
        action="store_true",
        help="Print the dynamically generated sandbox/MCP manual on startup",
    )
    args = parser.parse_args(argv)

    try:
        config = load_config(args.config)
    except (OSError, ValueError) as exc:
        print(f"Invalid sandbox configuration: {exc}", file=sys.stderr)
        return 2

    try:
        sandbox = SandboxExecutor(
            config=config,
            mcp_stdio=args.mcp_stdio,
            mcp_server_url=args.mcp_server,
        )
        sandbox.start()
    except Exception as exc:  # noqa: BLE001
        print(f"Failed to initialize sandbox/MCP connection: {exc}", file=sys.stderr)
        return 1

    try:
        tools_summary = ", ".join(sandbox.mcp_tool_names) if sandbox.mcp_tool_names else "none"
        print(
            f"Sandbox ready (timeout: {config.max_execution_time_seconds}s, "
            f"MCP callables: {tools_summary}). "
            "Type 'exit' or press Ctrl+D to quit."
        )
        if args.show_manual:
            print("\n" + sandbox.generate_manual() + "\n")

        while True:
            try:
                entry = _read_entry()
                if entry is None:
                    return 0
                print(sandbox.run(entry).to_observation())
            except KeyboardInterrupt:
                print("\nKeyboardInterrupt")
                return 130
            except SystemExit as exc:
                print(f"[sandboxed code requested exit: {exc.code}]")
                return int(exc.code) if isinstance(exc.code, int) else 1
    finally:
        sandbox.close()


if __name__ == "__main__":
    sys.exit(main())
