from __future__ import annotations

import ast
import contextlib
import json
import os
import re
import shutil
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any

import uvicorn
from mcp.server.fastmcp import FastMCP
from starlette.applications import Starlette
from starlette.routing import Mount

mcp = FastMCP(
    name="Perf Runner MCP",
    instructions="Run pytest / pytest-benchmark bundles in isolated workspaces.",
    stateless_http=True,
    json_response=True,
    streamable_http_path="/",
)

ROOT = Path(os.getenv("PERF_RUNNER_ROOT", "./perf_runner_workspaces")).resolve()
ROOT.mkdir(parents=True, exist_ok=True)


def _extract_value_args(value: dict[str, Any] | str | None) -> Any:
    """Support n8n-style wrappers while keeping direct MCP calls working."""
    if isinstance(value, dict):
        inner = value.get("value")
        if isinstance(inner, dict):
            return inner
    return value


def _strip_fence(text: str) -> str:
    text = text.strip()
    m = re.fullmatch(r"```(?:json|python|py)?\s*(.*?)```", text, re.S)
    return m.group(1).strip() if m else text


def _safe_relpath(path: str, fallback: str) -> str:
    path = (path or fallback).strip()
    if not re.fullmatch(r"[a-zA-Z0-9._/\-]+", path):
        return fallback
    if path.startswith("/") or ".." in path.split("/"):
        return fallback
    return path


def _normalize_requirements(value: Any) -> list[str]:
    if value is None:
        items = []
    elif isinstance(value, str):
        items = re.split(r"[\n,]+", value)
    elif isinstance(value, list):
        items = [str(x) for x in value]
    else:
        items = [str(value)]

    seen = set()
    result = []
    for item in items:
        item = item.strip()
        if item and item not in seen:
            seen.add(item)
            result.append(item)
    return result


def _normalize_bundle(obj: dict[str, Any]) -> dict[str, Any]:
    if not obj.get("source_code") or not obj.get("test_code"):
        raise ValueError("Bundle must contain source_code and test_code.")

    source_code = str(obj["source_code"])
    test_code = str(obj["test_code"])

    ast.parse(source_code)
    ast.parse(test_code)

    source_path = _safe_relpath(str(obj.get("source_path", "subject.py")), "subject.py")
    test_path = _safe_relpath(
        str(obj.get("test_path", "tests/perf/test_generated_perf.py")),
        "tests/perf/test_generated_perf.py",
    )
    runner = str(obj.get("runner", "pytest")).strip() or "pytest"
    requirements = _normalize_requirements(obj.get("requirements"))

    if "pytest" not in requirements:
        requirements.append("pytest")
    if runner == "pytest-benchmark" and "pytest-benchmark" not in requirements:
        requirements.append("pytest-benchmark")

    return {
        "schema_version": str(obj.get("schema_version", "1.0")),
        "source_path": source_path,
        "source_code": source_code,
        "test_path": test_path,
        "test_code": test_code,
        "runner": runner,
        "requirements": requirements,
        "entrypoint_candidates": obj.get("entrypoint_candidates", []),
    }


def _extract_bundle(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None

    if isinstance(value, dict):
        if value.get("source_code") and value.get("test_code"):
            return _normalize_bundle(value)

        for key in (
            "output",
            "raw_text",
            "chatInput",
            "text",
            "payload",
            "data",
            "response",
            "bundle",
            "value",
        ):
            if key in value:
                bundle = _extract_bundle(value[key])
                if bundle:
                    return bundle

        for v in value.values():
            bundle = _extract_bundle(v)
            if bundle:
                return bundle
        return None

    if isinstance(value, list):
        for item in value:
            bundle = _extract_bundle(item)
            if bundle:
                return bundle
        return None

    if isinstance(value, str):
        text = _strip_fence(value.strip())
        if not text:
            return None

        m = re.search(
            r"<PERF_RUN_BUNDLE_JSON>\s*(\{.*\})\s*</PERF_RUN_BUNDLE_JSON>",
            text,
            re.S,
        )
        if m:
            text = m.group(1).strip()

        try:
            parsed = json.loads(text)
            return _extract_bundle(parsed)
        except Exception:
            return None

    return None


def _workspace_path(workspace_id: str) -> Path:
    safe = re.sub(r"[^a-zA-Z0-9._-]+", "-", workspace_id.strip())
    return (ROOT / safe).resolve()


def _venv_python(workspace: Path) -> Path:
    if os.name == "nt":
        return workspace / ".venv" / "Scripts" / "python.exe"
    return workspace / ".venv" / "bin" / "python"


def _resolve_python_executable(python_executable: str | None) -> str:
    """Use the interpreter that launched this server unless an explicit path is supplied.

    This avoids Windows uv shim failures such as:
    "did not find executable at .../uv/python/cpython.../python.exe".
    """
    env_python = os.getenv("PERF_RUNNER_PYTHON", "").strip()
    candidate = (python_executable or "").strip()

    if env_python:
        return env_python
    if not candidate or candidate.lower() in {"python", "python.exe", "py"}:
        return sys.executable
    return candidate


def _write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _run(cmd: list[str], cwd: Path, timeout_sec: int) -> dict[str, Any]:
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=timeout_sec,
    )
    return {
        "command": cmd,
        "returncode": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
    }


def _stage_bundle(workspace: Path, bundle: dict[str, Any]) -> None:
    _write_text(workspace / bundle["source_path"], bundle["source_code"])
    _write_text(workspace / bundle["test_path"], bundle["test_code"])
    _write_text(workspace / "requirements.txt", "\n".join(bundle["requirements"]) + "\n")
    _write_text(
        workspace / "tests" / "conftest.py",
        (
            "import sys\n"
            "from pathlib import Path\n"
            "ROOT = Path(__file__).resolve().parents[1]\n"
            "if str(ROOT) not in sys.path:\n"
            "    sys.path.insert(0, str(ROOT))\n"
        ),
    )


def _read_benchmark_summary(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"benchmarks": [], "analysis_text": "No benchmark.json produced."}

    data = json.loads(path.read_text(encoding="utf-8"))
    benches = []
    for bench in data.get("benchmarks", []):
        stats = bench.get("stats", {})
        benches.append(
            {
                "name": bench.get("fullname") or bench.get("name"),
                "mean_ms": round(stats.get("mean", 0.0) * 1000, 6) if isinstance(stats.get("mean"), (int, float)) else None,
                "median_ms": round(stats.get("median", 0.0) * 1000, 6) if isinstance(stats.get("median"), (int, float)) else None,
                "min_ms": round(stats.get("min", 0.0) * 1000, 6) if isinstance(stats.get("min"), (int, float)) else None,
                "max_ms": round(stats.get("max", 0.0) * 1000, 6) if isinstance(stats.get("max"), (int, float)) else None,
                "rounds": stats.get("rounds"),
                "ops": stats.get("ops"),
            }
        )

    lines = [
        f"{b['name']}: mean={b['mean_ms']} ms, median={b['median_ms']} ms, min={b['min_ms']} ms, max={b['max_ms']} ms, rounds={b['rounds']}, ops={b['ops']}"
        for b in benches
    ]
    return {
        "benchmarks": benches,
        "analysis_text": "\n".join(lines) if lines else "No benchmark entries found.",
    }


@mcp.tool()
def run_test_bundle(
    output: str | None = None,
    raw_text: str | None = None,
    chatInput: str | None = None,
    text: str | None = None,
    payload: str | None = None,
    python_executable: str | None = None,
    timeout_sec: int = 1800,
    cleanup: bool = False,
    value: dict[str, Any] | str | None = None,
    sessionId: str | None = None,
    action: str | None = None,
    tool: str | None = None,
    toolCallId: str | None = None,
) -> dict[str, Any]:
    args = _extract_value_args(value)
    incoming: dict[str, Any] = {
        "output": output,
        "raw_text": raw_text,
        "chatInput": chatInput,
        "text": text,
        "payload": payload,
    }

    if isinstance(args, dict):
        for key in (
            "output",
            "raw_text",
            "chatInput",
            "text",
            "payload",
            "data",
            "response",
            "bundle",
            "source_code",
            "test_code",
            "source_path",
            "test_path",
            "runner",
            "requirements",
            "entrypoint_candidates",
        ):
            if key in args and args[key] is not None:
                incoming[key] = args[key]
        python_executable = args.get("python_executable", python_executable)
        timeout_sec = int(args.get("timeout_sec", timeout_sec))
        cleanup = bool(args.get("cleanup", cleanup))
        incoming["value"] = args
    elif args is not None:
        incoming["value"] = args
        incoming["payload"] = args

    bundle = _extract_bundle(incoming)
    if not bundle:
        return {
            "ok": False,
            "stage": "parse_bundle",
            "error": "No runnable JSON bundle found in input.",
        }

    workspace_id = f"perf-job-{uuid.uuid4().hex[:8]}"
    workspace = _workspace_path(workspace_id)
    workspace.mkdir(parents=True, exist_ok=False)
    (workspace / "artifacts").mkdir(exist_ok=True)

    try:
        _stage_bundle(workspace, bundle)

        resolved_python = _resolve_python_executable(python_executable)
        venv_result = _run([resolved_python, "-m", "venv", ".venv"], workspace, 300)
        if venv_result["returncode"] != 0:
            return {
                "ok": False,
                "stage": "create_venv",
                "error": venv_result["stderr"] or venv_result["stdout"],
                "workspace_id": workspace_id,
                "workspace_path": str(workspace),
            }

        py = _venv_python(workspace)

        pip_upgrade = _run([str(py), "-m", "pip", "install", "--upgrade", "pip"], workspace, timeout_sec)
        pip_install = _run([str(py), "-m", "pip", "install", "-r", "requirements.txt"], workspace, timeout_sec)

        _write_text(workspace / "artifacts" / "pip-upgrade.log", pip_upgrade["stdout"] + "\n" + pip_upgrade["stderr"])
        _write_text(workspace / "artifacts" / "pip-install.log", pip_install["stdout"] + "\n" + pip_install["stderr"])

        if pip_install["returncode"] != 0:
            return {
                "ok": False,
                "stage": "install_requirements",
                "error": pip_install["stderr"] or pip_install["stdout"],
                "workspace_id": workspace_id,
                "workspace_path": str(workspace),
                "bundle": bundle,
            }

        benchmark_json = workspace / "artifacts" / "benchmark.json"
        if bundle["runner"] == "pytest-benchmark":
            cmd = [str(py), "-m", "pytest", "tests", "-q", f"--benchmark-json={benchmark_json}"]
        else:
            cmd = [str(py), "-m", "pytest", "tests", "-q"]

        test_run = _run(cmd, workspace, timeout_sec)

        _write_text(workspace / "artifacts" / "pytest.stdout.log", test_run["stdout"])
        _write_text(workspace / "artifacts" / "pytest.stderr.log", test_run["stderr"])

        summary = _read_benchmark_summary(benchmark_json)

        return {
            "ok": test_run["returncode"] == 0,
            "stage": "done" if test_run["returncode"] == 0 else "run_tests",
            "workspace_id": workspace_id,
            "workspace_path": str(workspace),
            "runner": bundle["runner"],
            "requirements": bundle["requirements"],
            "bundle": {
                "source_path": bundle["source_path"],
                "test_path": bundle["test_path"],
                "entrypoint_candidates": bundle.get("entrypoint_candidates", []),
            },
            "benchmark_summary": summary,
            "test_returncode": test_run["returncode"],
            "stdout_tail": test_run["stdout"][-12000:],
            "stderr_tail": test_run["stderr"][-12000:],
            "artifacts": {
                "benchmark_json": str(benchmark_json),
                "stdout_log": str(workspace / "artifacts" / "pytest.stdout.log"),
                "stderr_log": str(workspace / "artifacts" / "pytest.stderr.log"),
                "pip_install_log": str(workspace / "artifacts" / "pip-install.log"),
            },
            "ignored_metadata": {
                "sessionId": sessionId,
                "action": action,
                "tool": tool,
                "toolCallId": toolCallId,
            },
        }
    finally:
        if cleanup:
            shutil.rmtree(workspace, ignore_errors=True)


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
        port=int(os.getenv("PORT", "9003")),
    )

# Start with: python RunTest_Server_fixed.py
# MCP endpoint: http://127.0.0.1:9003/mcp
