from __future__ import annotations

import ast
import contextlib
import json
import os
import re
import sys
from typing import Any

import uvicorn
from mcp.server.fastmcp import FastMCP
from starlette.applications import Starlette
from starlette.routing import Mount

mcp = FastMCP(
    name="Python Test Generation Helper MCP",
    instructions="Analyze Python code and return metadata used by downstream test generation.",
    stateless_http=True,
    json_response=True,
    streamable_http_path="/",
)


def _extract_value_args(value: dict[str, Any] | str | None) -> Any:
    """Support n8n-style wrappers while keeping direct MCP calls working."""
    if isinstance(value, dict):
        inner = value.get("value")
        if isinstance(inner, dict):
            return inner
    return value


def _strip_code_fence(text: str) -> str:
    text = text.strip()
    match = re.fullmatch(r"```(?:python|py)?\s*(.*?)```", text, re.S)
    return match.group(1).strip() if match else text


def _extract_text_from_any(value: Any) -> str:
    """
    Try very hard to extract source code text from mixed inputs:
    - plain source code string
    - JSON string
    - dict with raw_text/chatInput
    - list containing dicts
    """
    if value is None:
        return ""

    if isinstance(value, str):
        text = value.strip()
        if not text:
            return ""

        # 如果本身就是 Python 代码，直接返回
        if "\n" in text or "def " in text or "class " in text or "import " in text:
            return text

        # 尝试把字符串当 JSON 再解一层
        try:
            parsed = json.loads(text)
            return _extract_text_from_any(parsed)
        except Exception:
            return text

    if isinstance(value, dict):
        for key in ("raw_text", "chatInput", "text", "source_code", "input", "payload", "value", "data", "merged_input"):
            if key in value:
                result = _extract_text_from_any(value[key])
                if result.strip():
                    return result
        return ""

    if isinstance(value, list):
        for item in value:
            result = _extract_text_from_any(item)
            if result.strip():
                return result
        return ""

    return str(value).strip()


def _clean_code(raw_text: str) -> str:
    code = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    code = code.replace("\ufeff", "").replace("\u200b", "")
    code = _strip_code_fence(code)

    # 去掉每行结尾空格
    lines = [line.rstrip() for line in code.split("\n")]
    code = "\n".join(lines).strip()

    return code


def _top_import_name(name: str) -> str:
    return name.split(".")[0]


def _stdlib_names() -> set[str]:
    return set(getattr(sys, "stdlib_module_names", set())) | {"__future__"}


def _has_main_guard(node: ast.AST) -> bool:
    if not isinstance(node, ast.If):
        return False
    try:
        text = ast.unparse(node.test)
        return "__name__" in text and "__main__" in text
    except Exception:
        return False


def _analyze_python_code(code: str) -> dict[str, Any]:
    tree = ast.parse(code)

    imports: list[str] = []
    functions: list[str] = []
    classes: list[str] = []
    has_main_guard = False

    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append(_top_import_name(alias.name))

        elif isinstance(node, ast.ImportFrom):
            if node.module and node.level == 0:
                imports.append(_top_import_name(node.module))

        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if not node.name.startswith("_"):
                functions.append(node.name)

        elif isinstance(node, ast.ClassDef):
            if not node.name.startswith("_"):
                classes.append(node.name)

        elif _has_main_guard(node):
            has_main_guard = True

    imports = sorted(set(imports))
    functions = sorted(set(functions))
    classes = sorted(set(classes))

    stdlib = _stdlib_names()
    third_party_imports = sorted([name for name in imports if name not in stdlib])

    if functions:
        recommended_runner = "pytest-benchmark"
        recommended_targets = functions[:3]
    else:
        recommended_runner = "pytest"
        recommended_targets = classes[:3]

    return {
        "imports": imports,
        "third_party_imports": third_party_imports,
        "functions": functions,
        "classes": classes,
        "has_main_guard": has_main_guard,
        "recommended_runner": recommended_runner,
        "recommended_targets": recommended_targets,
    }


@mcp.tool()
def analyze_python_code(
    raw_text: str | None = None,
    chatInput: str | None = None,
    text: str | None = None,
    payload: str | None = None,
    value: dict[str, Any] | str | None = None,
    sessionId: str | None = None,
    action: str | None = None,
    tool: str | None = None,
    toolCallId: str | None = None,
) -> dict[str, Any]:
    """
    Accepts either:
    1) pure Python code in raw_text
    2) full n8n-style object fields, then auto-extract raw_text/chatInput/source_code
    3) n8n wrappers such as {"value": {"source_code": "..."}, "tool": "..."}
    """
    args = _extract_value_args(value)
    merged_input = raw_text or chatInput or text or payload or ""

    # 再兜底一次，把整包对象/JSON字符串里的 raw_text、chatInput 或 source_code 抽出来
    extracted = _extract_text_from_any({
        "raw_text": raw_text,
        "chatInput": chatInput,
        "text": text,
        "payload": payload,
        "value": args,
        "sessionId": sessionId,
        "action": action,
        "tool": tool,
        "toolCallId": toolCallId,
        "merged_input": merged_input,
    })

    cleaned_code = _clean_code(extracted)

    if not cleaned_code:
        return {
            "ok": False,
            "error": "No usable Python source text found.",
            "source_path": "subject.py",
            "cleaned_code": "",
            "analysis": {},
            "requirements": ["pytest"],
        }

    try:
        analysis = _analyze_python_code(cleaned_code)
    except SyntaxError as e:
        return {
            "ok": False,
            "error": f"SyntaxError: {e.msg} at line {e.lineno}, column {e.offset}",
            "source_path": "subject.py",
            "cleaned_code": cleaned_code,
            "analysis": {},
            "requirements": ["pytest"],
        }
    except Exception as e:
        return {
            "ok": False,
            "error": f"{type(e).__name__}: {e}",
            "source_path": "subject.py",
            "cleaned_code": cleaned_code,
            "analysis": {},
            "requirements": ["pytest"],
        }

    requirements = ["pytest"]
    if analysis["recommended_runner"] == "pytest-benchmark":
        requirements.append("pytest-benchmark")

    for dep in analysis["third_party_imports"]:
        if dep not in requirements:
            requirements.append(dep)

    return {
        "ok": True,
        "source_path": "subject.py",
        "cleaned_code": cleaned_code,
        "analysis": analysis,
        "requirements": requirements,
        "ignored_metadata": {
            "sessionId": sessionId,
            "action": action,
            "tool": tool,
            "toolCallId": toolCallId,
        },
    }

@contextlib.asynccontextmanager
async def lifespan(app: Starlette):
    async with mcp.session_manager.run():
        yield


app = Starlette(
    routes=[Mount("/mcp", app=mcp.streamable_http_app())],
    lifespan=lifespan,
)


if __name__ == "__main__":
    uvicorn.run(
        app,
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "9001")),
    )

# Start with: python TestGen_Server_fixed.py
# MCP endpoint: http://127.0.0.1:9001/mcp
