import ast
import json
import re
from dataclasses import dataclass
from typing import Any, List, Optional


@dataclass
class ExtractionResult:
    """Result of parsing an LLM response into executable Python code."""

    code: Optional[str]
    format_detected: str
    is_valid: bool
    warning: Optional[str] = None


# Regex patterns for supported formats
_PYTHON_FENCE_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_UNCLOSED_PYTHON_FENCE_RE = re.compile(r"```(?:python|py)\s*\n(.*)$", re.DOTALL | re.IGNORECASE)
_GENERIC_FENCE_RE = re.compile(r"```\s*\n(.*?)```", re.DOTALL)

_XML_INVOKE_RE = re.compile(
    r'<invoke\s+name=["\']([a-zA-Z0-9_]+)["\']\s*>(.*?)</invoke>',
    re.DOTALL | re.IGNORECASE,
)
_XML_PARAM_RE = re.compile(
    r'<parameter\s+name=["\']([a-zA-Z0-9_]+)["\']\s*>(.*?)</parameter>',
    re.DOTALL | re.IGNORECASE,
)

_HERMES_TOOL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*(?:</tool_call>|$)", re.DOTALL | re.IGNORECASE)
_REACT_ACTION_RE = re.compile(r"Action:\s*([a-zA-Z0-9_]+)\s*\nAction Input:\s*(.+)", re.DOTALL)


def _coerce_arg_value(raw_value: str) -> Any:
    """Convert string parameter values from XML/ReAct into native Python literals when possible."""
    stripped = raw_value.strip()
    if not stripped:
        return ""
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        pass
    try:
        return ast.literal_eval(stripped)
    except (ValueError, SyntaxError):
        return stripped


def _build_python_call(func_name: str, args: dict[str, Any], index: int) -> str:
    """Render a Python function call that prints its return value for sandbox observation."""
    formatted_args = ", ".join(f"{k}={repr(v)}" for k, v in args.items())
    var_name = f"_tool_res_{index}"
    return f"{var_name} = {func_name}({formatted_args})\nprint({var_name})"


def _clean_trailing_artifacts(code: str) -> str:
    """Strip stop tags or hallucinated Observation markers accidentally left inside code."""
    code = re.sub(r"<end_code>\s*$", "", code, flags=re.IGNORECASE)
    # Cut off if the model started hallucinating an Observation block without closing the fence
    obs_match = re.search(r"\nObservation\s*:", code)
    if obs_match:
        code = code[: obs_match.start()]
    return code.strip()


def extract_code(llm_output: str) -> ExtractionResult:
    """Extract executable Python code from an LLM response across multiple tool-calling formats.

    Always populates `warning` when:
    - No valid code block was found
    - A malformed block or non-Python tool format was converted/rescued
    """
    if not llm_output or not llm_output.strip():
        return ExtractionResult(
            code=None,
            format_detected="none",
            is_valid=False,
            warning="No valid code block was found: the model returned an empty response.",
        )

    # 1. Primary: Properly closed ```python ... ``` blocks
    py_matches = _PYTHON_FENCE_RE.findall(llm_output)
    if py_matches:
        code = _clean_trailing_artifacts(py_matches[0])
        if not code:
            return ExtractionResult(
                code=None,
                format_detected="python",
                is_valid=False,
                warning="No valid code block was found: the ```python block was empty.",
            )
        warning = None
        if len(py_matches) > 1:
            warning = (
                f"Malformed multi-block response interpreted: found {len(py_matches)} ```python blocks, "
                "executed only the first block. Output a single ```python block per step."
            )
        return ExtractionResult(
            code=code,
            format_detected="python",
            is_valid=True,
            warning=warning,
        )

    # 2. Malformed Python block: unclosed ```python ... (e.g., cut off by stop sequence or missing closing ```)
    unclosed_match = _UNCLOSED_PYTHON_FENCE_RE.search(llm_output)
    if unclosed_match:
        code = _clean_trailing_artifacts(unclosed_match.group(1))
        if code:
            return ExtractionResult(
                code=code,
                format_detected="python_unclosed",
                is_valid=True,
                warning=(
                    "Malformed code block was interpreted anyway: missing closing ``` fence after ```python. "
                    "Extracted and executed the trailing code."
                ),
            )

    # 3. Generic fenced block: ``` ... ``` without 'python' language identifier
    generic_matches = _GENERIC_FENCE_RE.findall(llm_output)
    if generic_matches:
        candidate = _clean_trailing_artifacts(generic_matches[0])
        if candidate and not candidate.lstrip().startswith("<"):
            return ExtractionResult(
                code=candidate,
                format_detected="generic_block",
                is_valid=True,
                warning=(
                    "Malformed code block was interpreted anyway: missing 'python' language tag after ```. "
                    "Interpreted the fenced block as Python code."
                ),
            )

    # 4. Anthropic-style XML tool calls: <invoke name="..."><parameter name="...">...</parameter></invoke>
    xml_invokes = _XML_INVOKE_RE.findall(llm_output)
    if xml_invokes:
        lines: List[str] = []
        for idx, (tool_name, body) in enumerate(xml_invokes):
            params = {
                p_name: _coerce_arg_value(p_val)
                for p_name, p_val in _XML_PARAM_RE.findall(body)
            }
            lines.append(_build_python_call(tool_name, params, idx))
        return ExtractionResult(
            code="\n".join(lines),
            format_detected="xml_invoke",
            is_valid=True,
            warning=(
                "Non-Python format interpreted: converted XML <invoke> tool call(s) into Python function call(s). "
                "Prefer ```python blocks directly."
            ),
        )

    # 5. Hermes / JSON tool calls: <tool_call>{"name": "...", "arguments": {...}}</tool_call>
    hermes_matches = _HERMES_TOOL_RE.findall(llm_output)
    if hermes_matches:
        lines = []
        parse_errors: List[str] = []
        for idx, raw_json in enumerate(hermes_matches):
            try:
                obj = json.loads(raw_json)
                tool_name = obj.get("name")
                arguments = obj.get("arguments") or {}
                if isinstance(arguments, str):
                    arguments = json.loads(arguments)
                if not tool_name or not isinstance(arguments, dict):
                    parse_errors.append(f"Invalid tool_call schema: {raw_json[:120]}")
                    continue
                lines.append(_build_python_call(tool_name, arguments, idx))
            except json.JSONDecodeError as exc:
                parse_errors.append(f"Malformed JSON in <tool_call>: {exc}")

        if lines:
            extra = f" Skipped malformed calls: {'; '.join(parse_errors)}." if parse_errors else ""
            return ExtractionResult(
                code="\n".join(lines),
                format_detected="hermes_json",
                is_valid=True,
                warning=(
                    "Non-Python format interpreted: converted JSON <tool_call> into Python function call(s)."
                    f"{extra} Prefer ```python blocks directly."
                ),
            )

    # 6. ReAct format: Action: tool_name / Action Input: {...}
    react_match = _REACT_ACTION_RE.search(llm_output)
    if react_match:
        tool_name = react_match.group(1).strip()
        raw_input = react_match.group(2).strip()
        # Strip trailing Observation if the model continued generating
        obs_idx = raw_input.find("\nObservation:")
        if obs_idx != -1:
            raw_input = raw_input[:obs_idx].strip()

        parsed_input = _coerce_arg_value(raw_input)
        if isinstance(parsed_input, dict):
            code = _build_python_call(tool_name, parsed_input, 0)
        else:
            code = f"_tool_res_0 = {tool_name}({repr(parsed_input)})\nprint(_tool_res_0)"

        return ExtractionResult(
            code=code,
            format_detected="react",
            is_valid=True,
            warning=(
                "Non-Python format interpreted: converted ReAct Action/Action Input into a Python call. "
                "Prefer ```python blocks directly."
            ),
        )

    # 7. No valid code or tool call found
    return ExtractionResult(
        code=None,
        format_detected="none",
        is_valid=False,
        warning=(
            "No valid code block was found in your response. "
            "Wrap your Python code inside ```python and ``` tags and end with <end_code>."
        ),
    )