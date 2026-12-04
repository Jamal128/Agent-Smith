"""MCP (Model Context Protocol) client manager for the execution sandbox.

Supports both ``stdio`` and ``streamable HTTP`` transports, dynamically
discovers tools, resources, and prompts from any MCP server, bridges tool
invocations from the synchronous sandbox worker, and generates a live
Markdown tool manual for the LLM system prompt.
"""

from __future__ import annotations

import asyncio
import os
import shlex
import threading
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

try:
    from mcp.client.streamable_http import streamablehttp_client
except ImportError:  # pragma: no cover - compatibility across mcp SDK versions
    from mcp.client.streamable_http import streamable_http_client as streamablehttp_client  # type: ignore[no-redef]


@dataclass
class MCPToolSpec:
    """Normalized metadata for a single tool exposed by an MCP server."""

    name: str
    description: str
    input_schema: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MCPResourceSpec:
    """Normalized metadata for a resource exposed by an MCP server."""

    uri: str
    name: str
    description: str = ""
    mime_type: str = ""


@dataclass
class MCPPromptSpec:
    """Normalized metadata for a prompt template exposed by an MCP server."""

    name: str
    description: str = ""
    arguments: List[Dict[str, Any]] = field(default_factory=list)


class MCPClientManager:
    """Manages a persistent MCP client session on a background asyncio loop thread.

    Allows synchronous callers (:class:`sandbox.executor.SandboxExecutor`) to
    connect to an external MCP server over ``stdio`` or ``streamable HTTP``,
    inspect its capabilities, invoke tools/resources/prompts, and render
    up-to-date tool documentation.
    """

    def __init__(
        self,
        stdio_command: Optional[str] = None,
        server_url: Optional[str] = None,
        connect_timeout: float = 30.0,
    ) -> None:
        if bool(stdio_command) == bool(server_url):
            raise ValueError("Specify exactly one of 'stdio_command' or 'server_url'.")

        self.stdio_command = stdio_command
        self.server_url = server_url
        self.connect_timeout = connect_timeout

        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._run_event_loop, name="mcp-client-loop", daemon=True
        )
        self._exit_stack: Optional[AsyncExitStack] = None
        self._session: Optional[ClientSession] = None

        self.tools: Dict[str, MCPToolSpec] = {}
        self.resources: List[MCPResourceSpec] = []
        self.prompts: List[MCPPromptSpec] = []

    def _run_event_loop(self) -> None:
        """Entry point for the background asyncio event loop thread."""
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    def _submit(self, coro: Any, timeout: Optional[float] = None) -> Any:
        """Schedule a coroutine on the background loop and block until completion."""
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return future.result(timeout=timeout)

    # -- lifecycle ---------------------------------------------------------

    def connect(self) -> None:
        """Start the background loop, connect to the MCP server, and discover schemas."""
        if not self._thread.is_alive():
            self._thread.start()
        self._submit(self._async_connect(), timeout=self.connect_timeout)

    async def _async_connect(self) -> None:
        """Open transport + MCP ClientSession and populate discovered capabilities."""
        stack = AsyncExitStack()
        try:
            if self.stdio_command:
                parts = shlex.split(self.stdio_command)
                if not parts:
                    raise ValueError("Empty --mcp-stdio command.")
                params = StdioServerParameters(
                    command=parts[0],
                    args=parts[1:],
                    env=os.environ.copy(),
                )
                streams = await stack.enter_async_context(stdio_client(params))
            else:
                assert self.server_url is not None
                streams = await stack.enter_async_context(streamablehttp_client(self.server_url))

            read_stream, write_stream = streams[0], streams[1]
            session = await stack.enter_async_context(ClientSession(read_stream, write_stream))
            await session.initialize()

            self._exit_stack = stack
            self._session = session
            await self._discover_capabilities(session)
        except BaseException:
            await stack.aclose()
            raise

    async def _discover_capabilities(self, session: ClientSession) -> None:
        """Query tools, resources, and prompts advertised by the connected MCP server."""
        tools_resp = await session.list_tools()
        self.tools = {
            tool.name: MCPToolSpec(
                name=tool.name,
                description=(tool.description or "").strip(),
                input_schema=dict(tool.inputSchema or {}),
            )
            for tool in tools_resp.tools
        }

        try:
            resources_resp = await session.list_resources()
            self.resources = [
                MCPResourceSpec(
                    uri=str(res.uri),
                    name=res.name or str(res.uri),
                    description=(res.description or "").strip(),
                    mime_type=res.mimeType or "",
                )
                for res in resources_resp.resources
            ]
        except Exception:  # noqa: BLE001 - server may not implement resources
            self.resources = []

        try:
            prompts_resp = await session.list_prompts()
            self.prompts = [
                MCPPromptSpec(
                    name=prompt.name,
                    description=(prompt.description or "").strip(),
                    arguments=[
                        {
                            "name": arg.name,
                            "description": arg.description or "",
                            "required": bool(arg.required),
                        }
                        for arg in (prompt.arguments or [])
                    ],
                )
                for prompt in prompts_resp.prompts
            ]
        except Exception:  # noqa: BLE001 - server may not implement prompts
            self.prompts = []

    def close(self) -> None:
        """Close the MCP session, terminate stdio child processes, and stop the loop."""
        if self._exit_stack is not None and self._loop.is_running():
            try:
                self._submit(self._async_close(), timeout=10.0)
            except Exception:  # noqa: BLE001
                pass
        if self._loop.is_running():
            self._loop.call_soon_threadsafe(self._loop.stop)
        if self._thread.is_alive():
            self._thread.join(timeout=5.0)
        if not self._loop.is_closed():
            self._loop.close()

    async def _async_close(self) -> None:
        """Tear down the MCP AsyncExitStack cleanly."""
        stack, self._exit_stack = self._exit_stack, None
        self._session = None
        if stack is not None:
            await stack.aclose()

    # -- invocation --------------------------------------------------------

    @property
    def exposed_callable_names(self) -> List[str]:
        """Return all callable function names to inject into the sandbox namespace."""
        names = list(self.tools.keys())
        if self.resources and "read_mcp_resource" not in self.tools:
            names.append("read_mcp_resource")
        if self.prompts and "get_mcp_prompt" not in self.tools:
            names.append("get_mcp_prompt")
        return names

    def invoke(self, name: str, arguments: Dict[str, Any]) -> Any:
        """Invoke an MCP tool (or built-in resource/prompt accessor) synchronously."""
        if self._session is None:
            raise RuntimeError("MCP client session is not connected.")

        if name in self.tools:
            return self._submit(self._async_call_tool(name, arguments))
        if name == "read_mcp_resource" and self.resources:
            uri = arguments.get("uri")
            if not uri:
                raise ValueError("read_mcp_resource() requires keyword argument 'uri'.")
            return self._submit(self._async_read_resource(str(uri)))
        if name == "get_mcp_prompt" and self.prompts:
            prompt_name = arguments.get("name")
            if not prompt_name:
                raise ValueError("get_mcp_prompt() requires keyword argument 'name'.")
            prompt_args = arguments.get("arguments")
            return self._submit(self._async_get_prompt(str(prompt_name), prompt_args))

        raise ValueError(f"Unknown MCP callable '{name}'.")

    async def _async_call_tool(self, tool_name: str, arguments: Dict[str, Any]) -> str:
        """Execute an MCP tool call and normalize its content blocks into text."""
        assert self._session is not None
        result = await self._session.call_tool(tool_name, arguments=arguments)
        chunks: List[str] = []
        for item in result.content:
            text = getattr(item, "text", None)
            if text is not None:
                chunks.append(text)
            else:
                chunks.append(str(item))
        rendered = "\n".join(chunks)
        if getattr(result, "isError", False):
            raise RuntimeError(rendered or f"MCP tool '{tool_name}' reported an error.")
        return rendered

    async def _async_read_resource(self, uri: str) -> str:
        """Read an MCP resource by URI and return its text content."""
        assert self._session is not None
        result = await self._session.read_resource(uri)  # type: ignore[arg-type]
        parts: List[str] = []
        for content in result.contents:
            text = getattr(content, "text", None)
            if text is not None:
                parts.append(text)
            else:
                blob = getattr(content, "blob", None)
                parts.append(f"<binary blob: {len(blob) if blob else 0} bytes>")
        return "\n".join(parts)

    async def _async_get_prompt(
        self, name: str, arguments: Optional[Dict[str, str]] = None
    ) -> str:
        """Render an MCP prompt template and return concatenated message text."""
        assert self._session is not None
        result = await self._session.get_prompt(name, arguments=arguments)
        lines: List[str] = []
        for msg in result.messages:
            text = getattr(msg.content, "text", None) or str(msg.content)
            lines.append(f"[{msg.role}] {text}")
        return "\n".join(lines)

    # -- dynamic manual generation -----------------------------------------

    @staticmethod
    def _format_param_signature(schema: Dict[str, Any]) -> str:
        """Render a Python-style parameter list from a JSON Schema object."""
        props: Dict[str, Any] = schema.get("properties") or {}
        required = set(schema.get("required") or [])
        params: List[str] = []
        for param_name, meta in props.items():
            param_type = meta.get("type", "Any")
            if isinstance(param_type, list):
                param_type = " | ".join(str(t) for t in param_type)
            if param_name in required:
                params.append(f"{param_name}: {param_type}")
            else:
                default_val = meta.get("default", None)
                params.append(f"{param_name}: {param_type} = {default_val!r}")
        return ", ".join(params)

    def build_manual(self) -> str:
        """Generate dynamic Markdown documentation for all discovered MCP capabilities."""
        sections: List[str] = []

        if self.tools:
            tool_lines = ["### Available MCP Tools (Call Using Keyword Arguments)"]
            for spec in self.tools.values():
                sig = self._format_param_signature(spec.input_schema)
                tool_lines.append(f"- `{spec.name}({sig})`")
                if spec.description:
                    tool_lines.append(f"  {spec.description}")
                props: Dict[str, Any] = spec.input_schema.get("properties") or {}
                for p_name, p_meta in props.items():
                    p_desc = p_meta.get("description")
                    if p_desc:
                        tool_lines.append(f"  - `{p_name}`: {p_desc}")
            sections.append("\n".join(tool_lines))

        if self.resources:
            res_lines = [
                "### Available MCP Resources",
                "Call `read_mcp_resource(uri=\"...\")` to read any resource below:",
            ]
            for res in self.resources:
                desc = f" — {res.description}" if res.description else ""
                res_lines.append(f"- `{res.uri}` ({res.name}){desc}")
            sections.append("\n".join(res_lines))

        if self.prompts:
            prompt_lines = [
                "### Available MCP Prompts",
                "Call `get_mcp_prompt(name=\"...\", arguments={...})` to retrieve a prompt:",
            ]
            for pr in self.prompts:
                arg_names = ", ".join(a["name"] for a in pr.arguments)
                desc = f" — {pr.description}" if pr.description else ""
                prompt_lines.append(f"- `{pr.name}({arg_names})`{desc}")
            sections.append("\n".join(prompt_lines))

        return "\n\n".join(sections)
