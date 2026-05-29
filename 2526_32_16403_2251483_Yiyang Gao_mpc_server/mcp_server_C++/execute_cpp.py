import contextlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import uvicorn
from mcp.server.fastmcp import FastMCP
from starlette.applications import Starlette
from starlette.routing import Mount

mcp = FastMCP(
    name="C++ GoogleTest Execution MCP",
    instructions=(
        "Compile and run C++ GoogleTest unit tests in a fresh workspace, "
        "then return compact structured JSON results with gcov coverage."
    ),
    stateless_http=True,
    json_response=True,
    streamable_http_path="/",
)

HARDCODED_GXX = r"C:\ProgramData\mingw64\mingw64\bin\g++.exe"
HARDCODED_GCOV = r"C:\ProgramData\mingw64\mingw64\bin\gcov.exe"
HARDCODED_GTEST_ROOT = r"C:\ProgramData\mingw64\mingw64"

GTEST_XML_FILE = ".mcp_gtest_report.xml"
MISSING = object()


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
    5. {"value": {"source_code": "...", "test_code": "..."}}
    6. {"value": "{\"source_code\":\"...\",\"test_code\":\"...\"}"}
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
    path = Path(str(name))

    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"unsafe path: {name}")

    return path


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
            "cmd": cmd,
        }

    except subprocess.TimeoutExpired as exc:
        return {
            "returncode": None,
            "stdout": _trim(exc.stdout),
            "stderr": _trim(exc.stderr),
            "timed_out": True,
            "cmd": cmd,
        }

    except FileNotFoundError as exc:
        return {
            "returncode": None,
            "stdout": "",
            "stderr": str(exc),
            "timed_out": False,
            "cmd": cmd,
            "file_not_found": True,
        }


def _dedupe_strings(items: list[str]) -> list[str]:
    seen = set()
    out: list[str] = []

    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)

    return out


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


def _empty_summary() -> dict[str, int]:
    return {
        "collected": 0,
        "passed": 0,
        "failed": 0,
        "skipped": 0,
    }


def _gtest_include_dirs() -> list[str]:
    root = Path(HARDCODED_GTEST_ROOT)

    candidates = [
        root / "include",
        root,
    ]

    return [str(x) for x in candidates if x.exists()]


def _gtest_lib_dirs() -> list[str]:
    root = Path(HARDCODED_GTEST_ROOT)

    candidates = [
        root / "lib",
        root / "lib64",
        root / "x86_64-w64-mingw32" / "lib",
        root / "mingw64" / "lib",
    ]

    return [str(x) for x in candidates if x.exists()]


def _build_env() -> dict[str, str]:
    env = os.environ.copy()

    path_items = [
        str(Path(HARDCODED_GXX).parent),
        str(Path(HARDCODED_GTEST_ROOT) / "bin"),
        str(Path(HARDCODED_GTEST_ROOT) / "lib"),
        env.get("PATH", ""),
    ]

    env["PATH"] = os.pathsep.join([item for item in path_items if item])
    return env


def _test_includes_source(test_code: str, source_file_name: str) -> bool:
    escaped = re.escape(Path(source_file_name).name)

    return bool(
        re.search(rf'#\s*include\s*[<"]{escaped}[>"]', test_code)
        or re.search(rf'#\s*include\s*[<"]\./{escaped}[>"]', test_code)
    )


def _has_custom_main(code: str) -> bool:
    return bool(re.search(r"\bint\s+main\s*\(", code))


def _parse_gtest_xml(path: Path) -> tuple[dict[str, int], list[dict[str, Any]]]:
    if not path.exists():
        return _empty_summary(), []

    try:
        root = ET.fromstring(path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return _empty_summary(), []

    tests: list[dict[str, Any]] = []
    summary = _empty_summary()

    for case in root.iter("testcase"):
        name = case.attrib.get("name", "")
        classname = case.attrib.get("classname", "")
        nodeid = f"{classname}.{name}" if classname else name
        duration = float(case.attrib.get("time", "0") or 0.0)

        failure_nodes = list(case.findall("failure")) + list(case.findall("error"))
        skipped_nodes = list(case.findall("skipped"))

        if failure_nodes:
            outcome = "failed"
            summary["failed"] += 1
            message = "\n".join(
                _trim(
                    (node.attrib.get("message", "") or "")
                    + "\n"
                    + (node.text or ""),
                    4000,
                )
                for node in failure_nodes
            ).strip()
        elif skipped_nodes:
            outcome = "skipped"
            summary["skipped"] += 1
            message = "\n".join(
                _trim(
                    (node.attrib.get("message", "") or "")
                    + "\n"
                    + (node.text or ""),
                    2000,
                )
                for node in skipped_nodes
            ).strip()
        else:
            outcome = "passed"
            summary["passed"] += 1
            message = ""

        summary["collected"] += 1

        item: dict[str, Any] = {
            "nodeid": nodeid,
            "outcome": outcome,
            "duration": round(duration, 6),
        }

        if message:
            item["message"] = message

        tests.append(item)

    return summary, tests


def _strip_comments_preserve_lines(code: str) -> str:
    out: list[str] = []
    i = 0
    n = len(code)
    state = "normal"
    quote = ""

    while i < n:
        ch = code[i]
        nxt = code[i + 1] if i + 1 < n else ""

        if state == "normal":
            if ch == "/" and nxt == "/":
                out.append(" ")
                out.append(" ")
                i += 2
                state = "line_comment"
                continue

            if ch == "/" and nxt == "*":
                out.append(" ")
                out.append(" ")
                i += 2
                state = "block_comment"
                continue

            if ch in {"'", '"'}:
                quote = ch
                out.append(ch)
                i += 1
                state = "string"
                continue

            out.append(ch)
            i += 1
            continue

        if state == "line_comment":
            if ch == "\n":
                out.append("\n")
                state = "normal"
            else:
                out.append(" ")
            i += 1
            continue

        if state == "block_comment":
            if ch == "*" and nxt == "/":
                out.append(" ")
                out.append(" ")
                i += 2
                state = "normal"
                continue

            out.append("\n" if ch == "\n" else " ")
            i += 1
            continue

        if state == "string":
            out.append(ch)

            if ch == "\\" and i + 1 < n:
                out.append(code[i + 1])
                i += 2
                continue

            if ch == quote:
                state = "normal"

            i += 1
            continue

    return "".join(out)


def _line_of_pos(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


def _matching_brace(text: str, open_pos: int) -> int | None:
    depth = 0
    i = open_pos
    n = len(text)
    state = "normal"
    quote = ""

    while i < n:
        ch = text[i]

        if state == "normal":
            if ch in {"'", '"'}:
                quote = ch
                state = "string"
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return i

            i += 1
            continue

        if state == "string":
            if ch == "\\" and i + 1 < n:
                i += 2
                continue

            if ch == quote:
                state = "normal"

            i += 1
            continue

    return None


def _find_header_start(text: str, open_brace_pos: int) -> int:
    i = open_brace_pos - 1
    depth_paren = 0
    depth_angle = 0
    depth_square = 0

    while i >= 0:
        ch = text[i]

        if ch == ")":
            depth_paren += 1
        elif ch == "(":
            depth_paren = max(0, depth_paren - 1)
        elif ch == ">":
            depth_angle += 1
        elif ch == "<":
            depth_angle = max(0, depth_angle - 1)
        elif ch == "]":
            depth_square += 1
        elif ch == "[":
            depth_square = max(0, depth_square - 1)

        if depth_paren == 0 and depth_angle == 0 and depth_square == 0 and ch in ";{}":
            return i + 1

        i -= 1

    return 0


FUNC_HEADER_RE = re.compile(
    r"(?P<prefix>[\s\S]*?)"
    r"(?P<name>(?:[A-Za-z_]\w*::)*~?[A-Za-z_]\w*|operator\s*[^\s(]+)"
    r"\s*\((?P<params>[\s\S]*)\)\s*"
    r"(?P<suffix>(?:const|noexcept|override|final|mutable|&|&&|\s|->[\s\S]+)*)$"
)

CONTROL_KEYWORDS = {
    "if",
    "for",
    "while",
    "switch",
    "catch",
    "else",
    "do",
    "return",
    "sizeof",
    "static_assert",
}


def _normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _parse_function_header(header: str) -> dict[str, Any] | None:
    header = header.strip()
    header = re.sub(r"^\s*template\s*<[\s\S]*?>\s*", "", header).strip()

    if not header:
        return None

    if re.match(r"^(class|struct|namespace|enum|union)\b", header):
        return None

    match = FUNC_HEADER_RE.search(header)
    if not match:
        return None

    raw_name = _normalize_space(match.group("name"))
    simple_name = raw_name.split("::")[-1].strip()

    if simple_name in CONTROL_KEYWORDS:
        return None

    prefix = _normalize_space(match.group("prefix"))

    if prefix.startswith(("if ", "for ", "while ", "switch ", "catch ")):
        return None

    owner_class = raw_name.rsplit("::", 1)[0] if "::" in raw_name else None

    return {
        "name": simple_name,
        "qualified_name": raw_name,
        "owner_class": owner_class,
        "return_type": prefix or None,
        "signature": _normalize_space(header),
    }


def _collect_function_spans(source_code: str) -> list[dict[str, Any]]:
    clean = _strip_comments_preserve_lines(source_code)
    functions: list[dict[str, Any]] = []

    for match in re.finditer(r"\{", clean):
        open_pos = match.start()
        header_start = _find_header_start(clean, open_pos)
        header = clean[header_start:open_pos].strip()

        if ")" not in header:
            continue

        parsed = _parse_function_header(header)
        if not parsed:
            continue

        close_pos = _matching_brace(clean, open_pos)
        if close_pos is None:
            continue

        lineno = _line_of_pos(clean, header_start)
        end_lineno = _line_of_pos(clean, close_pos)
        body_lines = list(range(lineno + 1, end_lineno + 1))

        functions.append(
            {
                "name": parsed["qualified_name"],
                "line": lineno,
                "end_line": end_lineno,
                "body_lines": body_lines,
            }
        )

    seen = set()
    out: list[dict[str, Any]] = []

    for item in functions:
        key = (item["name"], item["line"], item["end_line"])
        if key not in seen:
            seen.add(key)
            out.append(item)

    return out


def _collect_boundary_points(source_code: str) -> list[dict[str, Any]]:
    clean = _strip_comments_preserve_lines(source_code)
    points: list[dict[str, Any]] = []

    for lineno, line in enumerate(clean.splitlines(), start=1):
        expr = _normalize_space(line)

        if not expr:
            continue

        if re.search(r"\bif\s*\(", expr):
            points.append({"kind": "branch_boundary", "line": lineno, "expr": expr})
        elif re.search(r"\bwhile\s*\(", expr):
            points.append({"kind": "loop_boundary", "line": lineno, "expr": expr})
        elif re.search(r"\bfor\s*\(", expr):
            points.append({"kind": "loop_boundary", "line": lineno, "expr": expr})
        elif re.search(r"\bassert\s*\(", expr):
            points.append({"kind": "assert_boundary", "line": lineno, "expr": expr})

        if re.search(r"\bthrow\b", expr):
            points.append({"kind": "throw_boundary", "line": lineno, "expr": expr})

        if re.search(r"[/%]\s*[^;]+", expr):
            points.append({"kind": "division_or_modulo_boundary", "line": lineno, "expr": expr})

        if (
            re.search(r"\[[^\]]+\]", expr)
            or re.search(r"\.(?:at|front|back)\s*\(", expr)
            or re.search(r"->(?:at|front|back)\s*\(", expr)
        ):
            points.append({"kind": "index_or_container_boundary", "line": lineno, "expr": expr})

        if re.search(r"==|!=|<=|>=|<|>", expr) and not expr.lstrip().startswith("#"):
            points.append({"kind": "comparison_boundary", "line": lineno, "expr": expr})

    seen = set()
    out: list[dict[str, Any]] = []

    for item in points:
        key = (item["kind"], item["line"], item["expr"])
        if key not in seen:
            seen.add(key)
            out.append(item)

    return out


def _parse_gcov_count(count_text: str) -> tuple[bool, bool]:
    s = count_text.strip()

    if s == "-":
        return False, False

    if not s:
        return False, False

    if s.startswith("#") or s.startswith("="):
        return True, False

    s = s.rstrip("*")

    try:
        return True, int(s) > 0
    except Exception:
        return True, False


def _branch_taken(branch_line: str) -> bool:
    s = branch_line.strip().lower()

    if "never executed" in s:
        return False

    if re.search(r"taken\s+0(?:\s|\(|%|$)", s):
        return False

    if "taken" in s:
        return True

    return False


def _parse_gcov_file(path: Path) -> dict[str, Any]:
    executed_lines: set[int] = set()
    missing_lines: list[int] = []
    branch_details: dict[int, list[dict[str, Any]]] = {}
    statement_total = 0
    statement_covered = 0
    branch_total = 0
    branch_covered = 0
    source = None
    last_code_line: int | None = None

    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if raw_line.lstrip().startswith("branch"):
            if last_code_line is not None:
                taken = _branch_taken(raw_line)
                branch_total += 1

                if taken:
                    branch_covered += 1

                branch_details.setdefault(last_code_line, []).append(
                    {
                        "line": last_code_line,
                        "covered": taken,
                        "raw": raw_line.strip(),
                    }
                )

            continue

        parts = raw_line.split(":", 2)
        if len(parts) != 3:
            continue

        count_text, line_text, source_text = parts

        try:
            line_no = int(line_text.strip())
        except Exception:
            continue

        if line_no == 0:
            meta = source_text.strip()

            if meta.startswith("Source:"):
                source = meta.split("Source:", 1)[1].strip()

            continue

        is_statement, executed = _parse_gcov_count(count_text)

        if is_statement:
            statement_total += 1
            last_code_line = line_no

            if executed:
                statement_covered += 1
                executed_lines.add(line_no)
            else:
                missing_lines.append(line_no)
        else:
            last_code_line = None

    return {
        "source": source,
        "executed_lines": sorted(executed_lines),
        "missing_lines": sorted(set(missing_lines)),
        "branch_details": branch_details,
        "summary": {
            "covered_lines": statement_covered,
            "num_statements": statement_total,
            "covered_branches": branch_covered,
            "num_branches": branch_total,
        },
    }


def _run_gcov(
    workdir: Path,
    source_path: Path,
    test_path: Path,
    env: dict[str, str],
    timeout_seconds: int,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    runs: list[dict[str, Any]] = []

    commands: list[list[str]] = [
        [HARDCODED_GCOV, "-b", "-c", "-o", str(workdir), source_path.name],
        [HARDCODED_GCOV, "-b", "-c", "-o", str(workdir), test_path.name],
    ]

    for gcno in sorted(workdir.glob("*.gcno")):
        commands.append([HARDCODED_GCOV, "-b", "-c", gcno.name])

    seen = set()
    deduped: list[list[str]] = []

    for cmd in commands:
        key = tuple(cmd)

        if key not in seen:
            seen.add(key)
            deduped.append(cmd)

    for cmd in deduped:
        runs.append(
            _run_cmd(
                cmd,
                cwd=workdir,
                env=env,
                timeout_seconds=max(30, timeout_seconds),
            )
        )

    source_name = source_path.name
    candidates: list[Path] = []

    for gcov_file in workdir.glob("*.gcov"):
        parsed_source = None

        try:
            for line in gcov_file.read_text(encoding="utf-8", errors="replace").splitlines()[:10]:
                parts = line.split(":", 2)

                if len(parts) == 3 and parts[2].strip().startswith("Source:"):
                    parsed_source = parts[2].strip().split("Source:", 1)[1].strip()
                    break
        except Exception:
            parsed_source = None

        if gcov_file.name == f"{source_name}.gcov":
            candidates.insert(0, gcov_file)
        elif parsed_source and Path(parsed_source).name == source_name:
            candidates.append(gcov_file)

    if not candidates:
        return runs, None

    return runs, _parse_gcov_file(candidates[0])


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
                "name": fn["name"],
                "line": fn.get("line"),
                "end_line": fn.get("end_line"),
                "covered": is_covered,
                "covered_body_lines": sorted(body_lines & executed_lines),
                "total_body_lines": len(body_lines),
            }
        )

    return _metric(covered, len(functions)), details


def _compute_boundary_coverage(
    source_code: str,
    executed_lines: set[int],
    branch_details_by_line: dict[int, list[dict[str, Any]]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    points = _collect_boundary_points(source_code)

    covered_units = 0
    total_units = 0
    details: list[dict[str, Any]] = []

    for point in points:
        line = int(point["line"])
        branches = branch_details_by_line.get(line, [])

        if branches:
            point_total = len(branches)
            point_covered = sum(1 for branch in branches if branch.get("covered"))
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
                "branches": branches,
            }
        )

    return _metric(covered_units, total_units), details


def _empty_coverage(enabled: bool, source_file_name: str) -> dict[str, Any]:
    return {
        "enabled": enabled,
        "tool": "g++ --coverage + gcov",
        "target": source_file_name,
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


def _build_coverage_report(
    *,
    enabled: bool,
    gcov_data: dict[str, Any] | None,
    source_code: str,
    source_file_name: str,
    gcov_runs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    base = _empty_coverage(enabled, source_file_name)

    if not enabled:
        return base

    if not gcov_data:
        base["error"] = "gcov output for target source was not generated or target source was not found"
        base["gcov_runs"] = gcov_runs or []
        return base

    executed_lines = {
        int(x)
        for x in (gcov_data.get("executed_lines") or [])
    }

    branch_details_raw = gcov_data.get("branch_details") or {}

    branch_details_by_line: dict[int, list[dict[str, Any]]] = {
        int(k): v
        for k, v in branch_details_raw.items()
    }

    summary = gcov_data.get("summary") or {}

    statement_metric = _metric(
        int(summary.get("covered_lines") or 0),
        int(summary.get("num_statements") or 0),
    )

    branch_metric = _metric(
        int(summary.get("covered_branches") or 0),
        int(summary.get("num_branches") or 0),
    )

    function_metric, function_details = _compute_function_coverage(
        source_code,
        executed_lines,
    )

    boundary_metric, boundary_details = _compute_boundary_coverage(
        source_code,
        executed_lines,
        branch_details_by_line,
    )

    base.update(
        {
            "available": True,
            "file": gcov_data.get("source") or source_file_name,
            "summary": {
                "statement": statement_metric,
                "branch": branch_metric,
                "function": function_metric,
                "boundary": boundary_metric,
            },
            "missing_lines": gcov_data.get("missing_lines") or [],
            "function_details": function_details,
            "boundary_details": boundary_details,
            "gcov_runs": gcov_runs or [],
        }
    )

    return base


def _coverage_percent_for_report(
    coverage: dict[str, Any],
    basis: str = "minimum",
) -> float | None:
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


def _classify_root_cause(
    *,
    phase: str,
    compile_log: str,
    run_log: str,
    timed_out: bool,
    failed_tests: list[dict[str, Any]],
) -> str:
    if phase == "environment":
        return "environment_setup_failed"

    if phase == "compile":
        low = compile_log.lower()

        if "no such file or directory" in low or "cannot find" in low:
            return "missing_dependency_or_file"

        if "undefined reference" in low or "ld returned" in low or "linker" in low:
            return "linker_or_gtest_dependency_issue"

        if "gtest" in low:
            return "gtest_dependency_issue"

        if "error:" in low:
            return "source_or_test_compile_error"

        return "compile_failed"

    if timed_out:
        return "timeout"

    low_run = run_log.lower()

    if "segmentation fault" in low_run or "access violation" in low_run:
        return "crash_or_memory_access_violation"

    if "divide by zero" in low_run or "floating point exception" in low_run:
        return "unhandled_zero_division_boundary"

    if failed_tests:
        if any("Expected" in (t.get("message") or "") or "Actual" in (t.get("message") or "") for t in failed_tests):
            return "source_behavior_mismatch_or_wrong_oracle"

        return "test_assertion_failure"

    return "unknown"


def _build_suggestions(
    root_cause: str,
    failed_tests: list[dict[str, Any]],
) -> list[str]:
    suggestions: list[str] = []

    if root_cause == "environment_setup_failed":
        suggestions.append("编译环境未就绪；检查硬编码的 g++、gcov、GoogleTest 根目录是否真实存在。")
    elif root_cause == "missing_dependency_or_file":
        suggestions.append("缺少头文件、库文件或 extra_files；检查 include_dirs、extra_files 和 GoogleTest 安装目录。")
    elif root_cause == "linker_or_gtest_dependency_issue":
        suggestions.append("链接失败；检查 gtest/gtest_main 库是否与当前 MinGW g++ ABI 匹配，并确认 lib 目录可被 -L 找到。")
    elif root_cause == "gtest_dependency_issue":
        suggestions.append("GoogleTest 依赖不可用；确认 HARDCODED_GTEST_ROOT 下存在 include/gtest 与可链接的 gtest 库。")
    elif root_cause == "source_or_test_compile_error":
        suggestions.append("源码或测试代码编译失败；先修复 C++ 语法、声明可见性、重复定义或 include 问题。")
    elif root_cause == "compile_failed":
        suggestions.append("编译失败；优先查看 compile.stderr 中第一条 error。")
    elif root_cause == "timeout":
        suggestions.append("测试执行超时；检查死循环、过大输入、阻塞 I/O，或适度调大 timeout_seconds。")
    elif root_cause == "crash_or_memory_access_violation":
        suggestions.append("运行时崩溃；重点检查空指针、越界访问、悬空引用和未初始化内存。")
    elif root_cause == "unhandled_zero_division_boundary":
        suggestions.append("存在除零边界未处理；建议在除法/取模前检查分母。")
    elif root_cause == "source_behavior_mismatch_or_wrong_oracle":
        suggestions.append("至少一个断言失败；逐条核对边界条件、预期值推导、以及源码真实行为。")
    elif root_cause == "test_assertion_failure":
        suggestions.append("测试断言失败；检查测试 oracle 是否与源码语义一致，或源码是否缺少边界处理。")
    else:
        suggestions.append("无法唯一定位根因；建议优先查看失败用例输出、编译日志和运行日志。")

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
            "覆盖率报告未生成或未匹配到目标源码；检查测试是否包含/链接了目标源码，以及 gcov 是否能找到 .gcno/.gcda 文件。"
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


def _default_source_file_name(module_name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", module_name or "target").strip("_")
    return f"{cleaned or 'target'}.cpp"


@mcp.tool()
def run_cpp_gtest_job(
    job_json: Any = None,
    value: Any = None,
    tool: Any = None,
) -> dict[str, Any]:
    """
    Compile and run C++ GoogleTest in a fresh workspace.

    Expected job schema:

    {
      "module_name": "target",
      "source_code": "...",
      "test_code": "...",
      "source_file_name": "target.cpp",
      "test_file_name": "test_target.cpp",
      "extra_files": {},
      "timeout_seconds": 60,
      "keep_artifacts": false,

      "cpp_standard": "c++17",
      "compile_flags": [],
      "link_flags": [],
      "include_dirs": [],

      "enable_coverage": true,
      "report_mode": "compact",
      "coverage_basis": "minimum",
      "min_coverage_percent": 100.0,
      "include_details": false
    }

    Notes:
    - If test_code includes #include "target.cpp", only the test file is compiled to avoid duplicate definitions.
    - Otherwise source_file_name and test_file_name are compiled together.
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
            'or {"value": {"source_code": "...", "test_code": "..."}}'
        )

    module_name = str(job.get("module_name", "target"))
    source_code = job["source_code"]
    test_code = job["test_code"]

    source_file_name = str(job.get("source_file_name") or _default_source_file_name(module_name))
    test_file_name = str(job.get("test_file_name") or f"test_{Path(source_file_name).stem}.cpp")

    extra_files = job.get("extra_files", {})
    timeout_seconds = int(job.get("timeout_seconds", 60))
    keep_artifacts = bool(job.get("keep_artifacts", False))

    cpp_standard = str(job.get("cpp_standard", "c++17")).lstrip("-std=")
    compile_flags = [str(x) for x in job.get("compile_flags", [])]
    link_flags = [str(x) for x in job.get("link_flags", [])]
    include_dirs = [str(x) for x in job.get("include_dirs", [])]

    enable_coverage = bool(job.get("enable_coverage", True))
    report_mode = str(job.get("report_mode", "compact")).lower()
    include_details = bool(job.get("include_details", False))
    coverage_basis = str(job.get("coverage_basis", "minimum")).lower()
    min_coverage_percent = float(job.get("min_coverage_percent", 100.0))

    compile_source_separately = job.get("compile_source_separately")

    if compile_source_separately is None:
        compile_source_separately = not _test_includes_source(test_code, source_file_name)
    else:
        compile_source_separately = bool(compile_source_separately)

    workdir = Path(tempfile.mkdtemp(prefix="mcp_cpp_gtest_"))

    try:
        source_path = workdir / _safe_relpath(source_file_name)
        source_path.parent.mkdir(parents=True, exist_ok=True)
        source_path.write_text(source_code, encoding="utf-8")

        test_path = workdir / _safe_relpath(test_file_name)
        test_path.parent.mkdir(parents=True, exist_ok=True)
        test_path.write_text(test_code, encoding="utf-8")

        for rel_name, content in extra_files.items():
            path = workdir / _safe_relpath(rel_name)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(str(content), encoding="utf-8")

        env = _build_env()

        missing_tools = []

        if not Path(HARDCODED_GXX).exists():
            missing_tools.append(HARDCODED_GXX)

        if enable_coverage and not Path(HARDCODED_GCOV).exists():
            missing_tools.append(HARDCODED_GCOV)

        if missing_tools:
            coverage = _empty_coverage(enable_coverage, source_file_name)

            details = {
                "status": "error",
                "assertion_target_met": False,
                "phase": "environment",
                "missing_tools": missing_tools,
                "summary": _empty_summary(),
                "tests": [],
                "coverage": coverage,
                "root_cause": "environment_setup_failed",
                "suggestions": _build_suggestions("environment_setup_failed", []),
                "workdir": str(workdir) if keep_artifacts else None,
            }

            if report_mode == "full":
                return details

            return _build_compact_report(
                assertions_passed=False,
                summary=_empty_summary(),
                coverage=coverage,
                root_cause="environment_setup_failed",
                suggestions=details["suggestions"],
                coverage_basis=coverage_basis,
                min_coverage_percent=min_coverage_percent,
                include_details=include_details,
                details=details,
            )

        exe_path = workdir / "mcp_gtest_runner.exe"

        inputs = [str(test_path)]

        if compile_source_separately:
            inputs.insert(0, str(source_path))

        include_args: list[str] = ["-I", str(workdir)]

        for include_dir in [*_gtest_include_dirs(), *include_dirs]:
            include_args.extend(["-I", include_dir])

        lib_args: list[str] = []

        for lib_dir in _gtest_lib_dirs():
            lib_args.extend(["-L", lib_dir])

        coverage_flags = ["--coverage"] if enable_coverage else []

        base_flags = [
            f"-std={cpp_standard}",
            "-O0",
            "-g",
            "-Wall",
            "-Wextra",
        ]

        libs = ["-lgtest"]

        if not _has_custom_main(test_code):
            libs.insert(0, "-lgtest_main")

        compile_cmd = [
            HARDCODED_GXX,
            *base_flags,
            *coverage_flags,
            *compile_flags,
            *include_args,
            *inputs,
            *lib_args,
            *libs,
            "-pthread",
            *coverage_flags,
            *link_flags,
            "-o",
            str(exe_path),
        ]

        compile_result = _run_cmd(
            compile_cmd,
            cwd=workdir,
            env=env,
            timeout_seconds=max(60, timeout_seconds),
        )

        if compile_result["timed_out"] or compile_result["returncode"] != 0:
            compile_log = (
                (compile_result.get("stdout") or "")
                + "\n"
                + (compile_result.get("stderr") or "")
            )

            root_cause = _classify_root_cause(
                phase="compile",
                compile_log=compile_log,
                run_log="",
                timed_out=bool(compile_result.get("timed_out")),
                failed_tests=[],
            )

            coverage = _empty_coverage(enable_coverage, source_file_name)
            suggestions = _build_suggestions(root_cause, [])

            details = {
                "status": "error",
                "assertion_target_met": False,
                "phase": "compile",
                "compile": compile_result,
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

        run_cmd = [
            str(exe_path),
            f"--gtest_output=xml:{GTEST_XML_FILE}",
        ]

        run_result = _run_cmd(
            run_cmd,
            cwd=workdir,
            env=env,
            timeout_seconds=timeout_seconds,
        )

        summary, tests = _parse_gtest_xml(workdir / GTEST_XML_FILE)

        failed_tests = [
            t
            for t in tests
            if t.get("outcome") == "failed"
        ]

        run_log = (
            (run_result.get("stdout") or "")
            + "\n"
            + (run_result.get("stderr") or "")
        )

        if summary["collected"] == 0 and run_result.get("returncode") == 0:
            summary = _empty_summary()

        gcov_runs: list[dict[str, Any]] = []
        gcov_data: dict[str, Any] | None = None

        if enable_coverage and not run_result.get("timed_out"):
            gcov_runs, gcov_data = _run_gcov(
                workdir,
                source_path,
                test_path,
                env,
                timeout_seconds,
            )

        coverage = _build_coverage_report(
            enabled=enable_coverage,
            gcov_data=gcov_data,
            source_code=source_code,
            source_file_name=source_file_name,
            gcov_runs=gcov_runs,
        )

        assertions_passed = (
            run_result.get("returncode") == 0
            and not run_result.get("timed_out")
            and int(summary.get("failed") or 0) == 0
        )

        root_cause = _classify_root_cause(
            phase="gtest",
            compile_log="",
            run_log=run_log,
            timed_out=bool(run_result.get("timed_out")),
            failed_tests=failed_tests,
        )

        if assertions_passed:
            suggestions = ["所有 GoogleTest 断言通过；从执行结果看，当前源码满足本轮单元测试目标。"]
            suggestions.extend(_coverage_suggestions(coverage))
        else:
            suggestions = _build_suggestions(root_cause, failed_tests)

        details = {
            "status": "passed" if assertions_passed else "failed",
            "assertion_target_met": assertions_passed,
            "phase": "gtest",
            "exit_code": run_result.get("returncode"),
            "compile": compile_result,
            "run": run_result,
            "summary": summary,
            "tests": tests,
            "coverage": coverage,
            "root_cause": root_cause,
            "suggestions": suggestions,
            "workdir": str(workdir) if keep_artifacts else None,
            "compile_source_separately": compile_source_separately,
        }

        if report_mode == "full":
            return details

        return _build_compact_report(
            assertions_passed=assertions_passed,
            summary=summary,
            coverage=coverage,
            root_cause=root_cause,
            suggestions=suggestions,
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
        port=int(os.getenv("PORT", "8006")),
    )
