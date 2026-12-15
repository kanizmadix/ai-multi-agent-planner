"""
Tool registry for agent tool-use.

Every tool is a plain Python callable wrapped in a small descriptor that also
exposes a JSON-schema for the Anthropic SDK.  Agents that need tools import
the ``TOOLS`` registry and dispatch via :func:`invoke_tool`.

Available tools
---------------
- web_fetch(url)          : HTTP GET, strips HTML to text.
- calculator(expression)  : safe math evaluation via Python ``ast``.
- file_read(path)         : reads from sandboxed workspace dir.
- file_write(path, ...)   : writes to sandboxed workspace dir.
- list_dir(path)          : lists sandboxed dir contents.
- current_time()          : ISO-8601 UTC timestamp.
- python_eval(code)       : run short Python in a subprocess with a timeout.
"""

from __future__ import annotations

import ast
import operator as op
import os
import subprocess
import sys
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from bs4 import BeautifulSoup

from config import settings
from exceptions import ToolError
from logger import get_logger
from models import ToolCall, ToolDefinition, ToolResult

log = get_logger(__name__)


# ---------------------------------------------------------------------------
# Sandbox helpers
# ---------------------------------------------------------------------------

def _workspace_root() -> Path:
    root = Path(settings.WORKSPACE_DIR).resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root


def _safe_path(rel: str) -> Path:
    root = _workspace_root()
    target = (root / rel).resolve()
    try:
        target.relative_to(root)
    except ValueError as e:
        raise ToolError("file", f"path escapes sandbox: {rel}") from e
    return target


# ---------------------------------------------------------------------------
# Tool implementations
# ---------------------------------------------------------------------------

def web_fetch(url: str, max_chars: int = 8000) -> dict[str, Any]:
    """Fetch a URL and return cleaned text content."""
    if not (url.startswith("http://") or url.startswith("https://")):
        raise ToolError("web_fetch", "url must start with http:// or https://")
    try:
        with httpx.Client(timeout=15.0, follow_redirects=True) as client:
            r = client.get(
                url,
                headers={"User-Agent": "ai-multi-agent-planner/1.0"},
            )
            r.raise_for_status()
            soup = BeautifulSoup(r.text, "lxml")
            for tag in soup(["script", "style", "noscript"]):
                tag.decompose()
            text = " ".join(soup.get_text(" ").split())
            return {
                "url": str(r.url),
                "status": r.status_code,
                "title": (soup.title.string.strip() if soup.title and soup.title.string else None),
                "text": text[:max_chars],
                "truncated": len(text) > max_chars,
            }
    except httpx.HTTPError as e:
        raise ToolError("web_fetch", f"HTTP error: {e}") from e


_AST_OPS: dict[type, Callable[..., Any]] = {
    ast.Add: op.add,
    ast.Sub: op.sub,
    ast.Mult: op.mul,
    ast.Div: op.truediv,
    ast.FloorDiv: op.floordiv,
    ast.Mod: op.mod,
    ast.Pow: op.pow,
    ast.USub: op.neg,
    ast.UAdd: op.pos,
}


def _safe_eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _safe_eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp):
        fn = _AST_OPS.get(type(node.op))
        if not fn:
            raise ToolError("calculator", f"operator {type(node.op).__name__} not allowed")
        return fn(_safe_eval_node(node.left), _safe_eval_node(node.right))
    if isinstance(node, ast.UnaryOp):
        fn = _AST_OPS.get(type(node.op))
        if not fn:
            raise ToolError("calculator", f"unary op {type(node.op).__name__} not allowed")
        return fn(_safe_eval_node(node.operand))
    raise ToolError("calculator", f"node {type(node).__name__} not allowed")


def calculator(expression: str) -> dict[str, Any]:
    """Safely evaluate a math expression."""
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as e:
        raise ToolError("calculator", f"syntax error: {e}") from e
    value = _safe_eval_node(tree)
    return {"expression": expression, "value": value}


def file_read(path: str) -> dict[str, Any]:
    target = _safe_path(path)
    if not target.is_file():
        raise ToolError("file_read", f"file not found: {path}")
    text = target.read_text(encoding="utf-8", errors="replace")
    return {"path": path, "content": text, "size": target.stat().st_size}


def file_write(path: str, content: str) -> dict[str, Any]:
    target = _safe_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return {"path": path, "bytes_written": len(content.encode("utf-8"))}


def list_dir(path: str = ".") -> dict[str, Any]:
    target = _safe_path(path)
    if not target.exists():
        raise ToolError("list_dir", f"path not found: {path}")
    if not target.is_dir():
        raise ToolError("list_dir", f"not a directory: {path}")
    entries = []
    for p in sorted(target.iterdir()):
        entries.append({
            "name": p.name,
            "type": "dir" if p.is_dir() else "file",
            "size": p.stat().st_size if p.is_file() else None,
        })
    return {"path": path, "entries": entries}


def current_time() -> dict[str, Any]:
    return {"iso": datetime.now(UTC).isoformat(), "epoch": time.time()}


def python_eval(code: str, timeout: float = 5.0) -> dict[str, Any]:
    """Execute short python code in a subprocess with a timeout."""
    try:
        completed = subprocess.run(
            [sys.executable, "-I", "-c", code],
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=str(_workspace_root()),
            env={"PATH": os.environ.get("PATH", "")},
        )
    except subprocess.TimeoutExpired as e:
        raise ToolError("python_eval", f"timeout after {timeout}s") from e
    return {
        "stdout": completed.stdout[-4000:],
        "stderr": completed.stderr[-2000:],
        "returncode": completed.returncode,
    }


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

TOOLS: dict[str, dict[str, Any]] = {
    "web_fetch": {
        "fn": web_fetch,
        "def": ToolDefinition(
            name="web_fetch",
            description="Fetch a web page over HTTP/HTTPS and return its cleaned text body.",
            parameters={
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Absolute URL to fetch."},
                    "max_chars": {"type": "integer", "default": 8000},
                },
                "required": ["url"],
            },
        ),
    },
    "calculator": {
        "fn": calculator,
        "def": ToolDefinition(
            name="calculator",
            description="Safely evaluate a mathematical expression (numbers, +, -, *, /, %, **).",
            parameters={
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "Math expression."},
                },
                "required": ["expression"],
            },
        ),
    },
    "file_read": {
        "fn": file_read,
        "def": ToolDefinition(
            name="file_read",
            description="Read a UTF-8 text file from the sandboxed workspace.",
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        ),
    },
    "file_write": {
        "fn": file_write,
        "def": ToolDefinition(
            name="file_write",
            description="Write UTF-8 text to a file inside the sandboxed workspace.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        ),
    },
    "list_dir": {
        "fn": list_dir,
        "def": ToolDefinition(
            name="list_dir",
            description="List the contents of a directory inside the sandboxed workspace.",
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string", "default": "."}},
            },
        ),
    },
    "current_time": {
        "fn": current_time,
        "def": ToolDefinition(
            name="current_time",
            description="Return the current UTC time in ISO-8601 format.",
            parameters={"type": "object", "properties": {}},
        ),
    },
    "python_eval": {
        "fn": python_eval,
        "def": ToolDefinition(
            name="python_eval",
            description="Execute a short Python snippet in an isolated subprocess and capture stdout/stderr.",
            parameters={
                "type": "object",
                "properties": {
                    "code": {"type": "string"},
                    "timeout": {"type": "number", "default": 5.0},
                },
                "required": ["code"],
            },
        ),
    },
}


def list_tools() -> list[ToolDefinition]:
    return [t["def"] for t in TOOLS.values()]


def anthropic_tools(names: list[str] | None = None) -> list[dict[str, Any]]:
    """Return tool defs in the Anthropic SDK shape."""
    selected = names or list(TOOLS.keys())
    return [TOOLS[n]["def"].to_anthropic() for n in selected if n in TOOLS]


def invoke_tool(name: str, arguments: dict[str, Any]) -> ToolResult:
    """Dispatch a tool call and return a ToolResult."""
    call = ToolCall(tool_name=name, arguments=arguments)
    if name not in TOOLS:
        return ToolResult(tool_name=name, ok=False, error=f"unknown tool: {name}")

    fn = TOOLS[name]["fn"]
    started = time.perf_counter()
    try:
        output = fn(**arguments)
        return ToolResult(
            tool_name=name,
            ok=True,
            output=output,
            duration_ms=(time.perf_counter() - started) * 1000.0,
        )
    except ToolError as e:
        return ToolResult(
            tool_name=name,
            ok=False,
            error=str(e),
            duration_ms=(time.perf_counter() - started) * 1000.0,
        )
    except Exception as e:  # noqa: BLE001
        log.exception("tool %s raised", name)
        return ToolResult(
            tool_name=name,
            ok=False,
            error=f"{type(e).__name__}: {e}",
            duration_ms=(time.perf_counter() - started) * 1000.0,
        )
    finally:
        _ = call  # placeholder for symmetry / future telemetry
