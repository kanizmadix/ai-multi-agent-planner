"""Tests for the tools registry."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest


def test_calculator_basic():
    from tools import calculator
    assert calculator("1 + 2")["value"] == 3
    assert calculator("(2 + 3) * 4")["value"] == 20
    assert calculator("2 ** 10")["value"] == 1024


def test_calculator_rejects_unsafe():
    from exceptions import ToolError
    from tools import calculator
    with pytest.raises(ToolError):
        calculator("__import__('os').system('ls')")


def test_current_time_returns_iso():
    from tools import current_time
    out = current_time()
    assert "iso" in out
    assert "T" in out["iso"]


def test_file_write_then_read(tmp_path, monkeypatch):
    monkeypatch.setenv("WORKSPACE_DIR", str(tmp_path))
    import importlib

    import tools as t
    importlib.reload(t)
    res = t.file_write("hello.txt", "world")
    assert res["bytes_written"] == 5
    read_back = t.file_read("hello.txt")
    assert read_back["content"] == "world"


def test_file_read_blocks_escape(tmp_path, monkeypatch):
    monkeypatch.setenv("WORKSPACE_DIR", str(tmp_path))
    import importlib

    import tools as t
    importlib.reload(t)
    from exceptions import ToolError
    with pytest.raises(ToolError):
        t.file_read("../../etc/passwd")


def test_list_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("WORKSPACE_DIR", str(tmp_path))
    import importlib

    import tools as t
    importlib.reload(t)
    t.file_write("a.txt", "x")
    t.file_write("sub/b.txt", "y")
    out = t.list_dir(".")
    names = [e["name"] for e in out["entries"]]
    assert "a.txt" in names and "sub" in names


def test_web_fetch_strips_html():
    from tools import web_fetch
    fake = MagicMock()
    fake.status_code = 200
    fake.url = "https://example.com/"
    fake.text = "<html><head><title>T</title></head><body><script>x</script><p>hello</p></body></html>"
    fake.raise_for_status = lambda: None
    with patch("tools.httpx.Client") as cm:
        cm.return_value.__enter__.return_value.get.return_value = fake
        out = web_fetch("https://example.com")
    assert "hello" in out["text"]
    assert "x" not in out["text"]
    assert out["title"] == "T"


def test_web_fetch_rejects_non_http():
    from exceptions import ToolError
    from tools import web_fetch
    with pytest.raises(ToolError):
        web_fetch("ftp://example.com")


def test_python_eval_runs():
    from tools import python_eval
    out = python_eval("print(2+2)")
    assert "4" in out["stdout"]
    assert out["returncode"] == 0


def test_invoke_tool_dispatch():
    from tools import invoke_tool
    out = invoke_tool("calculator", {"expression": "5*5"})
    assert out.ok and out.output["value"] == 25


def test_invoke_unknown_tool():
    from tools import invoke_tool
    out = invoke_tool("nope", {})
    assert not out.ok and "unknown" in out.error
