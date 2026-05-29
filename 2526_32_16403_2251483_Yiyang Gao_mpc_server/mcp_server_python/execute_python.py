import ast
import contextlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import uvicorn
from mcp.server.fastmcp import FastMCP
from starlette.applications import Starlette
from starlette.routing import Mount

mcp = FastMCP(
    name="Pytest Execution MCP",
    instructions=(
        "Run pytest inside a fresh Python virtual environment and return "
        "compact structured JSON results with coverage."
    ),
    stateless_http=True,
    json_response=True,
    streamable_http_path="/",
)

REPORT_FILE = ".mcp_pytest_report.json"
COVERAGE_FILE = ".mcp_coverage.json"
MISSING = object()

PYTEST_PLUGIN = r'''
import json
from pathlib import Path

REPORT = {
    "collected": 0,
    "tests": []
}
_SEEN_SKIPS = set()

def pytest_collection_modifyitems(session, config, items):
    REPORT["collected"] = len(items)

def pytest_runtest_logreport(report):
    duration = round(float(getattr(report, "duration", 0.0) or 0.0), 6)

    if report.when == "call":
        item = {
            "nodeid": report.nodeid,
            "outcome": report.outcome,
            "duration": duration,
        }
        if report.outcome != "passed":
            item["message"] = str(report.longrepr)
        REPORT["tests"].append(item)

    elif report.when == "setup" and report.outcome == "skipped":
        if report.nodeid not in _SEEN_SKIPS:
            _SEEN_SKIPS.add(report.nodeid)
            REPORT["tests"].append({
                "nodeid": report.nodeid,
                "outcome": "skipped",
                "duration": duration,
                "message": str(report.longrepr),
            })

def pytest_sessionfinish(session, exitstatus):
    summary = {
        "collected": REPORT["collected"],
        "passed": 0,
        "failed": 0,
        "skipped": 0
    }

    for item in REPORT["tests"]:
        outcome = item["outcome"]
        if outcome in summary:
            summary[outcome] += 1

    REPORT["summary"] = summary
    REPORT["exit_status"] = int(exitstatus)

    Path(".mcp_pytest_report.json").write_text(
        json.dumps(REPORT, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
'''


def _json_loads_if_possible(value: Any) -> Any:
    if not isinstance(value, str):
        return value

    s = value.strip()
    if not s:
        return value

    if (s.startswith("{") and s.endswith("}")) or (s.startswith("[") and s.endswith("]")):
        try:
            return json.loads(s)
        except Exception:
            return value

    return value


def _extract_value_args(value: Any) -> dict[str, Any]:
    """
    Compatible with n8n default MCP wrapper:

    1. {"job_json": "..."}
    2. {"value": {"job_json": "..."}, "tool": "..."}
    3. {"value": "{\"job_json\":\"...\"}", "tool": "..."}
    4. [{"value": "{\"job_json\":\"...\"}", "tool": "..."}]
    5. {"value": {"module_name": "...", "source_code": "...", "test_code": "..."}}
    6. {"value": "{\"module_name\":\"...\",\"source_code\":\"...\",\"test_code\":\"...\"}"}
    """
    value = _json_loads_if_possible(value)

    if isinstance(value, list):
        for item in value:
            extracted = _extract_value_args(item)
            if extracted:
                return extracted
        return {}

    if not isinstance(value, dict):
        return {}

    inner = value.get("value")
    if inner is not None:
        inner = _json_loads_if_possible(inner)

        if isinstance(inner, dict):
            return inner

        if isinstance(inner, list):
            return _extract_value_args(inner)

    return value


def _trim(text: str | bytes | None, max_chars: int = 12000) -> str:
    if not text:
        return ""

    if isinstance(text, bytes):
        text = text.decode("utf-8", errors="replace")

    text = str(text)

    if len(text) <= max_chars:
        return text

    return text[: max_chars // 2] + "\n...[truncated]...\n" + text[-max_chars // 2:]


def _safe_relpath(name: str) -> Path:
    path = Path(name)

    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"unsafe path: {name}")

    return path


def _validate_module_name(module_name: str) -> list[str]:
    parts = module_name.split(".")

    for part in parts:
        if not re.match(r"^[A-Za-z_]\w*$", part):
            raise ValueError(f"invalid module name part: {part}")

    return parts


def _write_module_source(workdir: Path, module_name: str, source_code: str) -> Path:
    parts = _validate_module_name(module_name)

    current = workdir

    for pkg in parts[:-1]:
        current = current / pkg
        current.mkdir(parents=True, exist_ok=True)

        init_file = current / "__init__.py"
        if not init_file.exists():
            init_file.write_text("", encoding="utf-8")

    module_path = current / f"{parts[-1]}.py"
    module_path.write_text(source_code, encoding="utf-8")

    return module_path


def _venv_python(venv_dir: Path) -> Path:
    if os.name == "nt":
        return venv_dir / "Scripts" / "python.exe"

    return venv_dir / "bin" / "python"


def _run_cmd(
    cmd: list[str],
    cwd: Path,
    env: dict[str, str],
    timeout_seconds: int,
) -> dict[str, Any]:
    try:
        completed = subprocess.run(
            cmd,
            cwd=str(cwd),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )

        return {
            "returncode": completed.returncode,
            "stdout": _trim(completed.stdout),
            "stderr": _trim(completed.stderr),
            "timed_out": False,
        }

    except subprocess.TimeoutExpired as exc:
        return {
            "returncode": None,
            "stdout": _trim(exc.stdout),
            "stderr": _trim(exc.stderr),
            "timed_out": True,
        }


def _read_report(workdir: Path) -> dict[str, Any]:
    path = workdir / REPORT_FILE

    if not path.exists():
        return {
            "collected": 0,
            "tests": [],
            "summary": {
                "collected": 0,
                "passed": 0,
                "failed": 0,
                "skipped": 0,
            },
            "exit_status": None,
        }

    return json.loads(path.read_text(encoding="utf-8"))


def _read_coverage_json(workdir: Path) -> dict[str, Any] | None:
    path = workdir / COVERAGE_FILE

    if not path.exists():
        return None

    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _safe_unparse(node: ast.AST | None) -> str | None:
    if node is None:
        return None

    try:
        return ast.unparse(node)
    except Exception:
        return ast.dump(node, include_attributes=False)


def _literal(node: ast.AST) -> Any:
    try:
        return ast.literal_eval(node)
    except Exception:
        return MISSING


def _node_line_set(node: ast.AST) -> set[int]:
    start = getattr(node, "lineno", None)
    end = getattr(node, "end_lineno", start)

    if start is None:
        return set()

    return set(range(int(start), int(end or start) + 1))


def _function_body_lines(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> list[int]:
    lines: set[int] = set()

    for stmt in fn.body:
        lines.update(_node_line_set(stmt))

    return sorted(lines)


def _collect_function_spans(source_code: str) -> list[dict[str, Any]]:
    try:
        tree = ast.parse(source_code)
    except SyntaxError:
        return []

    functions: list[dict[str, Any]] = []
    class_stack: list[str] = []
    function_stack: list[str] = []

    class Visitor(ast.NodeVisitor):
        def visit_ClassDef(self, node: ast.ClassDef) -> Any:
            class_stack.append(node.name)
            self.generic_visit(node)
            class_stack.pop()

        def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> Any:
            owner_parts = [*class_stack, *function_stack]
            qualified_name = ".".join([*owner_parts, node.name]) if owner_parts else node.name

            functions.append(
                {
                    "name": node.name,
                    "qualified_name": qualified_name,
                    "lineno": getattr(node, "lineno", None),
                    "end_lineno": getattr(node, "end_lineno", None),
                    "body_lines": _function_body_lines(node),
                }
            )

            function_stack.append(node.name)
            self.generic_visit(node)
            function_stack.pop()

        def visit_FunctionDef(self, node: ast.FunctionDef) -> Any:
            self._visit_function(node)

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> Any:
            self._visit_function(node)

    Visitor().visit(tree)

    return functions


def _param_names(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    args = fn.args

    params = {a.arg for a in getattr(args, "posonlyargs", [])}
    params.update(a.arg for a in args.args)
    params.update(a.arg for a in args.kwonlyargs)

    if args.vararg:
        params.add(args.vararg.arg)

    if args.kwarg:
        params.add(args.kwarg.arg)

    return params


def _param_refs(node: ast.AST, params: set[str]) -> set[str]:
    refs: set[str] = set()

    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and sub.id in params:
            refs.add(sub.id)

    return refs


def _is_len_call(node: ast.AST, params: set[str]) -> tuple[bool, str | None]:
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "len"
        and len(node.args) == 1
        and isinstance(node.args[0], ast.Name)
        and node.args[0].id in params
    ):
        return True, node.args[0].id

    return False, None


def _add_boundary_point(
    points: list[dict[str, Any]],
    *,
    kind: str,
    node: ast.AST,
    expr: str | None = None,
) -> None:
    line = getattr(node, "lineno", None)

    if line is None:
        return

    points.append(
        {
            "kind": kind,
            "line": int(line),
            "expr": expr or _safe_unparse(node),
        }
    )


def _collect_boundary_points(source_code: str) -> list[dict[str, Any]]:
    """
    Collect source-level boundary points.

    Boundary points include:
    - parameter comparison
    - len(...) threshold
    - if / while condition
    - assert
    - raise
    - subscript access
    - division / modulo risk
    - min / max / next empty iterable risk
    """
    try:
        tree = ast.parse(source_code)
    except SyntaxError:
        return []

    points: list[dict[str, Any]] = []
    param_stack: list[set[str]] = []

    class Visitor(ast.NodeVisitor):
        def _current_params(self) -> set[str]:
            return param_stack[-1] if param_stack else set()

        def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> Any:
            param_stack.append(_param_names(node))
            self.generic_visit(node)
            param_stack.pop()

        def visit_FunctionDef(self, node: ast.FunctionDef) -> Any:
            self._visit_function(node)

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> Any:
            self._visit_function(node)

        def visit_Compare(self, node: ast.Compare) -> Any:
            params = self._current_params()

            lefts = [node.left] + list(node.comparators[:-1])
            rights = list(node.comparators)

            for left, right in zip(lefts, rights):
                left_lit = _literal(left)
                right_lit = _literal(right)

                left_refs = _param_refs(left, params)
                right_refs = _param_refs(right, params)

                left_len, _ = _is_len_call(left, params)
                right_len, _ = _is_len_call(right, params)

                if (
                    (left_refs and right_lit is not MISSING)
                    or (right_refs and left_lit is not MISSING)
                    or left_len
                    or right_len
                ):
                    _add_boundary_point(
                        points,
                        kind="comparison_boundary",
                        node=node,
                    )
                    break

            self.generic_visit(node)

        def visit_If(self, node: ast.If) -> Any:
            params = self._current_params()

            if _param_refs(node.test, params) or any(
                isinstance(x, ast.Compare) for x in ast.walk(node.test)
            ):
                _add_boundary_point(
                    points,
                    kind="branch_boundary",
                    node=node,
                    expr=_safe_unparse(node.test),
                )

            self.generic_visit(node)

        def visit_While(self, node: ast.While) -> Any:
            params = self._current_params()

            if _param_refs(node.test, params) or any(
                isinstance(x, ast.Compare) for x in ast.walk(node.test)
            ):
                _add_boundary_point(
                    points,
                    kind="loop_boundary",
                    node=node,
                    expr=_safe_unparse(node.test),
                )

            self.generic_visit(node)

        def visit_Assert(self, node: ast.Assert) -> Any:
            _add_boundary_point(
                points,
                kind="assert_boundary",
                node=node,
                expr=_safe_unparse(node.test),
            )

            self.generic_visit(node)

        def visit_Raise(self, node: ast.Raise) -> Any:
            _add_boundary_point(
                points,
                kind="raise_boundary",
                node=node,
            )

            self.generic_visit(node)

        def visit_Subscript(self, node: ast.Subscript) -> Any:
            params = self._current_params()

            if _param_refs(node.value, params):
                _add_boundary_point(
                    points,
                    kind="index_boundary",
                    node=node,
                )

            self.generic_visit(node)

        def visit_BinOp(self, node: ast.BinOp) -> Any:
            params = self._current_params()

            if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and _param_refs(node.right, params):
                _add_boundary_point(
                    points,
                    kind="zero_division_boundary",
                    node=node,
                )

            self.generic_visit(node)

        def visit_Call(self, node: ast.Call) -> Any:
            params = self._current_params()

            if (
                isinstance(node.func, ast.Name)
                and node.func.id in {"min", "max", "next"}
                and node.args
                and _param_refs(node.args[0], params)
            ):
                _add_boundary_point(
                    points,
                    kind="empty_iterable_boundary",
                    node=node,
                )

            self.generic_visit(node)

    Visitor().visit(tree)

    seen = set()
    deduped: list[dict[str, Any]] = []

    for item in points:
        key = (
            item.get("kind"),
            item.get("line"),
            item.get("expr"),
        )

        if key not in seen:
            seen.add(key)
            deduped.append(item)

    return deduped


def _pct(covered: float | int, total: float | int) -> float | None:
    if not total:
        return None

    return round(float(covered) * 100.0 / float(total), 2)


def _metric(covered: int, total: int) -> dict[str, Any]:
    percent = _pct(covered, total)

    return {
        "covered": int(covered),
        "total": int(total),
        "percent": percent,
        "percent_display": "N/A" if percent is None else f"{percent:.2f}%",
    }


def _normalize_cov_key(key: str) -> str:
    return key.replace("\\", "/").lstrip("./")


def _find_file_coverage(
    coverage_json: dict[str, Any] | None,
    workdir: Path,
    module_path: Path,
) -> tuple[str | None, dict[str, Any] | None]:
    if not coverage_json:
        return None, None

    files = coverage_json.get("files") or {}

    if not isinstance(files, dict):
        return None, None

    module_rel = _normalize_cov_key(str(module_path.relative_to(workdir)))
    module_abs = _normalize_cov_key(str(module_path))

    normalized: dict[str, tuple[str, dict[str, Any]]] = {
        _normalize_cov_key(k): (k, v)
        for k, v in files.items()
        if isinstance(v, dict)
    }

    for candidate in (module_rel, module_abs):
        if candidate in normalized:
            return normalized[candidate]

    for norm_key, original in normalized.items():
        if norm_key.endswith("/" + module_rel) or norm_key.endswith(module_rel):
            return original

    for norm_key, original in normalized.items():
        if Path(norm_key).name == module_path.name:
            return original

    return None, None


def _compute_function_coverage(
    source_code: str,
    executed_lines: set[int],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    functions = _collect_function_spans(source_code)

    details: list[dict[str, Any]] = []
    covered = 0

    for fn in functions:
        body_lines = set(fn.get("body_lines") or [])
        is_covered = bool(body_lines & executed_lines)

        if is_covered:
            covered += 1

        details.append(
            {
                "name": fn["qualified_name"],
                "line": fn.get("lineno"),
                "covered": is_covered,
                "covered_body_lines": sorted(body_lines & executed_lines),
                "total_body_lines": len(body_lines),
            }
        )

    return _metric(covered, len(functions)), details


def _compute_boundary_coverage(
    source_code: str,
    executed_lines: set[int],
    executed_branches: set[tuple[int, int]],
    missing_branches: set[tuple[int, int]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    points = _collect_boundary_points(source_code)

    covered_units = 0
    total_units = 0
    details: list[dict[str, Any]] = []

    for point in points:
        line = int(point["line"])

        exec_arcs = sorted([arc for arc in executed_branches if arc[0] == line])
        miss_arcs = sorted([arc for arc in missing_branches if arc[0] == line])
        all_arcs = sorted(set(exec_arcs) | set(miss_arcs))

        if all_arcs:
            point_total = len(all_arcs)
            point_covered = len(set(exec_arcs))
            mode = "branch_arcs"
        else:
            point_total = 1
            point_covered = 1 if line in executed_lines else 0
            mode = "line"

        covered_units += point_covered
        total_units += point_total

        details.append(
            {
                **point,
                "mode": mode,
                "covered": point_covered == point_total and point_total > 0,
                "covered_units": point_covered,
                "total_units": point_total,
                "executed_branches": [list(x) for x in exec_arcs],
                "missing_branches": [list(x) for x in miss_arcs],
            }
        )

    return _metric(covered_units, total_units), details


def _build_coverage_report(
    *,
    coverage_enabled: bool,
    coverage_json: dict[str, Any] | None,
    workdir: Path,
    module_path: Path,
    module_name: str,
    source_code: str,
) -> dict[str, Any]:
    base: dict[str, Any] = {
        "enabled": coverage_enabled,
        "tool": "pytest-cov + coverage.py",
        "report_file": COVERAGE_FILE,
        "target": module_name,
        "available": False,
        "summary": {
            "statement": _metric(0, 0),
            "branch": _metric(0, 0),
            "function": _metric(0, 0),
            "boundary": _metric(0, 0),
        },
        "function_details": [],
        "boundary_details": [],
    }

    if not coverage_enabled:
        return base

    cov_key, file_cov = _find_file_coverage(
        coverage_json,
        workdir,
        module_path,
    )

    if not file_cov:
        base["error"] = "coverage json was not generated or target module was not found in coverage data"
        return base

    summary = file_cov.get("summary") or {}

    executed_lines = {
        int(x)
        for x in (file_cov.get("executed_lines") or [])
    }

    executed_branches = {
        tuple(map(int, x))
        for x in (file_cov.get("executed_branches") or [])
        if len(x) == 2
    }

    missing_branches = {
        tuple(map(int, x))
        for x in (file_cov.get("missing_branches") or [])
        if len(x) == 2
    }

    statement_metric = _metric(
        int(summary.get("covered_lines") or 0),
        int(summary.get("num_statements") or 0),
    )

    branch_metric = _metric(
        int(summary.get("covered_branches") or len(executed_branches)),
        int(summary.get("num_branches") or (len(executed_branches) + len(missing_branches))),
    )

    function_metric, function_details = _compute_function_coverage(
        source_code,
        executed_lines,
    )

    boundary_metric, boundary_details = _compute_boundary_coverage(
        source_code,
        executed_lines,
        executed_branches,
        missing_branches,
    )

    base.update(
        {
            "available": True,
            "file": cov_key,
            "summary": {
                "statement": statement_metric,
                "branch": branch_metric,
                "function": function_metric,
                "boundary": boundary_metric,
            },
            "missing_lines": file_cov.get("missing_lines") or [],
            "excluded_lines": file_cov.get("excluded_lines") or [],
            "function_details": function_details,
            "boundary_details": boundary_details,
            "raw_totals": coverage_json.get("totals") if isinstance(coverage_json, dict) else None,
        }
    )

    return base


def _classify_root_cause(
    run_log: str,
    module_filename: str,
    test_filename: str,
    install_failed: bool,
    timed_out: bool,
    failed_tests: list[dict[str, Any]],
) -> str:
    if install_failed:
        return "dependency_or_installation_issue"

    if timed_out:
        return "timeout"

    if "SyntaxError" in run_log and test_filename in run_log:
        return "test_code_error"

    if "SyntaxError" in run_log and module_filename in run_log:
        return "source_code_error"

    if "ModuleNotFoundError" in run_log:
        return "missing_dependency_or_file"

    if any("AssertionError" in (t.get("message") or "") for t in failed_tests):
        return "source_behavior_mismatch_or_wrong_oracle"

    if any(
        "ValueError" in (t.get("message") or "")
        and "DID NOT RAISE" in (t.get("message") or "")
        for t in failed_tests
    ):
        return "missing_validation_in_source"

    if "ZeroDivisionError" in run_log:
        return "unhandled_zero_division_boundary"

    if "IndexError" in run_log:
        return "unhandled_index_boundary"

    if "TypeError" in run_log:
        return "type_handling_issue"

    return "unknown"


def _build_suggestions(
    root_cause: str,
    run_log: str,
    failed_tests: list[dict[str, Any]],
) -> list[str]:
    suggestions: list[str] = []

    if root_cause == "dependency_or_installation_issue":
        suggestions.append("依赖安装失败；检查 requirements 是否完整、版本是否可安装。")
    elif root_cause == "timeout":
        suggestions.append("测试执行超时；检查死循环、过大输入、阻塞 I/O，或适度调大 timeout。")
    elif root_cause == "test_code_error":
        suggestions.append("失败更像是测试代码问题；先修复 pytest 语法/导入/测试构造，再重新执行。")
    elif root_cause == "source_code_error":
        suggestions.append("源代码存在语法错误；先修复源代码后再评估单元测试目标。")
    elif root_cause == "missing_dependency_or_file":
        suggestions.append("缺少依赖或额外文件；补齐 requirements 或 extra_files。")
    elif root_cause == "source_behavior_mismatch_or_wrong_oracle":
        suggestions.append("至少一个断言失败；逐条核对边界条件、预期值推导、以及源代码真实行为。")
    elif root_cause == "missing_validation_in_source":
        suggestions.append("某些边界输入应抛异常但实际未抛；建议补充输入校验和明确的异常分支。")
    elif root_cause == "unhandled_zero_division_boundary":
        suggestions.append("存在除零边界未处理；建议在除法/取模前检查分母。")
    elif root_cause == "unhandled_index_boundary":
        suggestions.append("存在空序列/短序列边界未处理；建议在下标访问前检查长度。")
    elif root_cause == "type_handling_issue":
        suggestions.append("存在类型边界处理问题；建议明确输入类型约束并增加防御式分支。")
    else:
        suggestions.append("无法唯一定位根因；建议优先查看失败用例的 traceback 与断言信息。")

    for item in failed_tests[:5]:
        msg = item.get("message", "")
        if msg:
            suggestions.append(
                f"重点检查失败用例 {item['nodeid']}：{_trim(msg, 400)}"
            )

    return suggestions


def _coverage_suggestions(coverage: dict[str, Any]) -> list[str]:
    if not coverage.get("enabled"):
        return []

    if not coverage.get("available"):
        return [
            "覆盖率报告未生成或未匹配到目标模块；检查测试是否导入了目标模块，以及 --cov target 是否正确。"
        ]

    suggestions: list[str] = []
    summary = coverage.get("summary") or {}

    for name, cn in (
        ("statement", "语句"),
        ("branch", "分支"),
        ("function", "函数"),
        ("boundary", "边界"),
    ):
        metric = summary.get(name) or {}
        percent = metric.get("percent")

        if percent is not None and percent < 100:
            suggestions.append(
                f"{cn}覆盖率为 {metric.get('percent_display')}；建议补齐未覆盖的 {cn} 用例。"
            )

    uncovered_boundaries = [
        x
        for x in coverage.get("boundary_details", [])
        if not x.get("covered")
    ]

    for item in uncovered_boundaries[:5]:
        suggestions.append(
            f"未完全覆盖边界点：line {item.get('line')}，kind={item.get('kind')}，expr={item.get('expr')}。"
        )

    return suggestions


def _dedupe_strings(items: list[str]) -> list[str]:
    seen = set()
    out = []

    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)

    return out


def _coverage_percent_for_report(
    coverage: dict[str, Any],
    basis: str = "minimum",
) -> float | None:
    """
    Convert detailed coverage into one report-level percentage.

    basis options:
    - minimum: min(statement, branch, function, boundary)
    - average: average of available metrics
    - statement
    - branch
    - function
    - boundary
    """
    if not coverage or not coverage.get("available"):
        return None

    summary = coverage.get("summary") or {}
    values: dict[str, float] = {}

    for key in ("statement", "branch", "function", "boundary"):
        pct = (summary.get(key) or {}).get("percent")

        if isinstance(pct, (int, float)):
            values[key] = float(pct)

    if not values:
        return None

    basis = (basis or "minimum").lower()

    if basis in values:
        return round(values[basis], 2)

    if basis == "average":
        return round(sum(values.values()) / len(values), 2)

    return round(min(values.values()), 2)


def _build_compact_report(
    *,
    assertions_passed: bool,
    summary: dict[str, Any],
    coverage: dict[str, Any],
    root_cause: str,
    suggestions: list[str],
    coverage_basis: str = "minimum",
    min_coverage_percent: float = 100.0,
    include_details: bool = False,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    total_tests = int(summary.get("collected") or 0)
    passed = int(summary.get("passed") or 0)
    failed = int(summary.get("failed") or 0)

    coverage_percent = _coverage_percent_for_report(
        coverage,
        basis=coverage_basis,
    )

    coverage_enabled = bool((coverage or {}).get("enabled"))

    if coverage_enabled:
        coverage_ok = (
            coverage_percent is not None
            and coverage_percent >= min_coverage_percent
        )
    else:
        coverage_ok = True

    objective_met = bool(assertions_passed and coverage_ok)

    if objective_met:
        final_root_cause = "none"
        final_suggestions: list[str] = []
    elif assertions_passed and not coverage_ok:
        final_root_cause = "insufficient_coverage"
        final_suggestions = _coverage_suggestions(coverage)
    else:
        final_root_cause = root_cause or "unknown"
        final_suggestions = suggestions

    result: dict[str, Any] = {
        "objective_met": objective_met,
        "summary": {
            "total_tests": total_tests,
            "passed": passed,
            "failed": failed,
            "coverage_percent": coverage_percent,
        },
        "root_cause": final_root_cause,
        "suggestions": _dedupe_strings(final_suggestions),
    }

    if include_details and details is not None:
        result["details"] = details

    return result


def _empty_summary() -> dict[str, int]:
    return {
        "collected": 0,
        "passed": 0,
        "failed": 0,
        "skipped": 0,
    }


@mcp.tool()
def run_pytest_job(
    job_json: Any = None,
    value: Any = None,
    tool: Any = None,
) -> dict[str, Any]:
    """
    Run pytest in a fresh virtual environment.

    Expected job schema:

    {
      "module_name": "target_module",
      "source_code": "...",
      "test_code": "...",
      "test_file_name": "test_target_module.py",
      "requirements": ["pytest"],
      "extra_files": {},
      "timeout_seconds": 60,
      "keep_artifacts": false,

      "enable_coverage": true,
      "report_mode": "compact",
      "coverage_basis": "minimum",
      "min_coverage_percent": 100.0,
      "include_details": false
    }

    report_mode:
    - compact: return concise report
    - full: return full pytest / coverage details

    coverage_basis:
    - minimum: min(statement, branch, function, boundary)
    - average
    - statement
    - branch
    - function
    - boundary
    """
    _ = tool

    args = _extract_value_args(value)
    raw_job = args.get("job_json", job_json)

    if raw_job is None and (
        args.get("source_code") is not None
        or args.get("test_code") is not None
    ):
        raw_job = args

    raw_job = _json_loads_if_possible(raw_job)

    if isinstance(raw_job, dict):
        job = raw_job
    elif isinstance(raw_job, str) and raw_job.strip():
        job = json.loads(raw_job)
    else:
        raise ValueError(
            "job_json is required. Supported formats: "
            '{"job_json": "..."} or {"value": {"job_json": "..."}} '
            'or {"value": "{\"job_json\": \"...\"}"} '
            'or {"value": {"module_name": "...", "source_code": "...", "test_code": "..."}}'
        )

    module_name = job.get("module_name", "target_module")
    source_code = job["source_code"]
    test_code = job["test_code"]
    test_file_name = job.get(
        "test_file_name",
        f"test_{module_name.split('.')[-1]}.py",
    )

    requirements = list(dict.fromkeys(job.get("requirements", [])))
    extra_files = job.get("extra_files", {})
    timeout_seconds = int(job.get("timeout_seconds", 60))
    keep_artifacts = bool(job.get("keep_artifacts", False))

    enable_coverage = bool(job.get("enable_coverage", True))
    report_mode = str(job.get("report_mode", "compact")).lower()
    include_details = bool(job.get("include_details", False))
    coverage_basis = str(job.get("coverage_basis", "minimum")).lower()
    min_coverage_percent = float(job.get("min_coverage_percent", 100.0))

    workdir = Path(tempfile.mkdtemp(prefix="mcp_pytest_"))

    try:
        module_path = _write_module_source(
            workdir,
            module_name,
            source_code,
        )

        test_path = workdir / _safe_relpath(test_file_name)
        test_path.parent.mkdir(parents=True, exist_ok=True)
        test_path.write_text(test_code, encoding="utf-8")

        test_relpath = str(test_path.relative_to(workdir)).replace(os.sep, "/")

        for rel_name, content in extra_files.items():
            path = workdir / _safe_relpath(rel_name)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")

        (workdir / "conftest.py").write_text(
            PYTEST_PLUGIN,
            encoding="utf-8",
        )

        venv_dir = workdir / ".venv"

        create_venv = _run_cmd(
            [sys.executable, "-m", "venv", str(venv_dir)],
            cwd=workdir,
            env=os.environ.copy(),
            timeout_seconds=max(60, timeout_seconds),
        )

        if create_venv["timed_out"] or create_venv["returncode"] != 0:
            coverage = _build_coverage_report(
                coverage_enabled=enable_coverage,
                coverage_json=None,
                workdir=workdir,
                module_path=module_path,
                module_name=module_name,
                source_code=source_code,
            )

            details = {
                "status": "error",
                "assertion_target_met": False,
                "phase": "create_venv",
                "create_venv": create_venv,
                "summary": _empty_summary(),
                "tests": [],
                "coverage": coverage,
                "root_cause": "environment_setup_failed",
                "suggestions": ["虚拟环境创建失败；检查 Python 运行时和文件权限。"],
                "workdir": str(workdir) if keep_artifacts else None,
            }

            if report_mode == "full":
                return details

            return _build_compact_report(
                assertions_passed=False,
                summary=_empty_summary(),
                coverage=coverage,
                root_cause="environment_setup_failed",
                suggestions=["虚拟环境创建失败；检查 Python 运行时和文件权限。"],
                coverage_basis=coverage_basis,
                min_coverage_percent=min_coverage_percent,
                include_details=include_details,
                details=details,
            )

        py = _venv_python(venv_dir)

        env = os.environ.copy()
        env["PYTHONNOUSERSITE"] = "1"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
        env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"

        base_packages = ["pytest"]

        if enable_coverage:
            base_packages.append("pytest-cov")

        install_packages = list(dict.fromkeys([*base_packages, *requirements]))

        install = _run_cmd(
            [str(py), "-m", "pip", "install", *install_packages],
            cwd=workdir,
            env=env,
            timeout_seconds=max(120, timeout_seconds),
        )

        if install["timed_out"] or install["returncode"] != 0:
            root_cause = "dependency_or_installation_issue"

            coverage = _build_coverage_report(
                coverage_enabled=enable_coverage,
                coverage_json=None,
                workdir=workdir,
                module_path=module_path,
                module_name=module_name,
                source_code=source_code,
            )

            suggestions = _build_suggestions(
                root_cause,
                install["stdout"] + "\n" + install["stderr"],
                [],
            )

            details = {
                "status": "error",
                "assertion_target_met": False,
                "phase": "install",
                "install": install,
                "summary": _empty_summary(),
                "tests": [],
                "coverage": coverage,
                "root_cause": root_cause,
                "suggestions": suggestions,
                "workdir": str(workdir) if keep_artifacts else None,
            }

            if report_mode == "full":
                return details

            return _build_compact_report(
                assertions_passed=False,
                summary=_empty_summary(),
                coverage=coverage,
                root_cause=root_cause,
                suggestions=suggestions,
                coverage_basis=coverage_basis,
                min_coverage_percent=min_coverage_percent,
                include_details=include_details,
                details=details,
            )

        pytest_cmd = [
            str(py),
            "-m",
            "pytest",
            "-q",
            test_relpath,
        ]

        if enable_coverage:
            pytest_cmd.extend(
                [
                    "-p",
                    "pytest_cov",
                    f"--cov={module_name}",
                    "--cov-branch",
                    f"--cov-report=json:{COVERAGE_FILE}",
                    "--cov-report=term-missing:skip-covered",
                ]
            )

        run = _run_cmd(
            pytest_cmd,
            cwd=workdir,
            env=env,
            timeout_seconds=timeout_seconds,
        )

        report = _read_report(workdir)

        summary = report.get(
            "summary",
            _empty_summary(),
        )

        tests = report.get("tests", [])
        failed_tests = [
            t
            for t in tests
            if t.get("outcome") == "failed"
        ]

        run_log = (
            (run.get("stdout", "") or "")
            + "\n"
            + (run.get("stderr", "") or "")
        )

        coverage_json = _read_coverage_json(workdir)

        coverage = _build_coverage_report(
            coverage_enabled=enable_coverage,
            coverage_json=coverage_json,
            workdir=workdir,
            module_path=module_path,
            module_name=module_name,
            source_code=source_code,
        )

        root_cause = _classify_root_cause(
            run_log=run_log,
            module_filename=module_path.name,
            test_filename=Path(test_relpath).name,
            install_failed=False,
            timed_out=bool(run.get("timed_out")),
            failed_tests=failed_tests,
        )

        suggestions = _build_suggestions(
            root_cause,
            run_log,
            failed_tests,
        )

        passed = (
            run.get("returncode") == 0
            and not run.get("timed_out")
        )

        if passed:
            final_suggestions = [
                "所有断言通过；从执行结果看，当前源码满足本轮单元测试目标。"
            ]
            final_suggestions.extend(_coverage_suggestions(coverage))
        else:
            final_suggestions = suggestions

        details = {
            "status": "passed" if passed else "failed",
            "assertion_target_met": passed,
            "phase": "pytest",
            "exit_code": run.get("returncode"),
            "install": install,
            "run": run,
            "summary": summary,
            "tests": tests,
            "coverage": coverage,
            "root_cause": root_cause,
            "suggestions": final_suggestions,
            "workdir": str(workdir) if keep_artifacts else None,
        }

        if report_mode == "full":
            return details

        return _build_compact_report(
            assertions_passed=passed,
            summary=summary,
            coverage=coverage,
            root_cause=root_cause,
            suggestions=final_suggestions,
            coverage_basis=coverage_basis,
            min_coverage_percent=min_coverage_percent,
            include_details=include_details,
            details=details,
        )

    finally:
        if not keep_artifacts:
            shutil.rmtree(workdir, ignore_errors=True)


@contextlib.asynccontextmanager
async def lifespan(app: Starlette):
    async with mcp.session_manager.run():
        yield


app = Starlette(
    routes=[
        Mount("/mcp", app=mcp.streamable_http_app())
    ],
    lifespan=lifespan,
)


if __name__ == "__main__":
    uvicorn.run(
        app,
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "8002")),
    )
