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
    name="JUnit Execution MCP",
    instructions=(
        "Compile and run Java unit tests in a fresh Maven project and return "
        "compact structured JSON results with JaCoCo coverage."
    ),
    stateless_http=True,
    json_response=True,
    streamable_http_path="/",
)

JACOCO_XML = "target/site/jacoco/jacoco.xml"
SUREFIRE_DIR = "target/surefire-reports"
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
    5. {"value": {"module_name": "com.example.Target", "source_code": "...", "test_code": "..."}}
    6. {"value": "{\"module_name\":\"com.example.Target\",\"source_code\":\"...\",\"test_code\":\"...\"}"}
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


def _run_cmd(cmd: list[str], cwd: Path, env: dict[str, str], timeout_seconds: int) -> dict[str, Any]:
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
    except FileNotFoundError as exc:
        return {
            "returncode": None,
            "stdout": "",
            "stderr": str(exc),
            "timed_out": False,
            "cmd": cmd,
            "not_found": True,
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "returncode": None,
            "stdout": _trim(exc.stdout),
            "stderr": _trim(exc.stderr),
            "timed_out": True,
            "cmd": cmd,
        }


def _mask_java_source(source: str) -> str:
    chars = list(source)
    i = 0
    n = len(chars)
    state = "normal"
    quote = ""
    escaped = False

    while i < n:
        ch = chars[i]
        nxt = chars[i + 1] if i + 1 < n else ""
        if state == "normal":
            if ch == "/" and nxt == "/":
                chars[i] = chars[i + 1] = " "
                i += 2
                state = "line_comment"
                continue
            if ch == "/" and nxt == "*":
                chars[i] = chars[i + 1] = " "
                i += 2
                state = "block_comment"
                continue
            if source.startswith('"""', i):
                chars[i] = chars[i + 1] = chars[i + 2] = " "
                i += 3
                state = "text_block"
                continue
            if ch in {'"', "'"}:
                quote = ch
                chars[i] = " "
                i += 1
                state = "literal"
                escaped = False
                continue
            i += 1
            continue
        if state == "line_comment":
            if ch == "\n":
                state = "normal"
            else:
                chars[i] = " "
            i += 1
            continue
        if state == "block_comment":
            if ch == "*" and nxt == "/":
                chars[i] = chars[i + 1] = " "
                i += 2
                state = "normal"
                continue
            if ch != "\n":
                chars[i] = " "
            i += 1
            continue
        if state == "text_block":
            if source.startswith('"""', i):
                chars[i] = chars[i + 1] = chars[i + 2] = " "
                i += 3
                state = "normal"
                continue
            if ch != "\n":
                chars[i] = " "
            i += 1
            continue
        if state == "literal":
            if ch != "\n":
                chars[i] = " "
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == quote:
                state = "normal"
            i += 1
            continue
    return "".join(chars)


def _line_of_pos(source: str, pos: int) -> int:
    return source.count("\n", 0, max(0, pos)) + 1


def _find_matching_brace(masked: str, open_pos: int) -> int | None:
    depth = 0
    for i in range(open_pos, len(masked)):
        ch = masked[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
    return None


def _extract_package(source: str, masked: str | None = None) -> str | None:
    masked = masked if masked is not None else _mask_java_source(source)
    match = re.search(r"(?m)^\s*package\s+([A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*)*)\s*;", masked)
    return match.group(1) if match else None


def _extract_primary_type(source: str, masked: str | None = None) -> str | None:
    masked = masked if masked is not None else _mask_java_source(source)
    public_re = re.compile(r"\bpublic\s+(?:abstract\s+|final\s+|sealed\s+|non-sealed\s+|static\s+)*(?:class|interface|enum|record)\s+([A-Za-z_$][\w$]*)\b")
    match = public_re.search(masked)
    if match:
        return match.group(1)
    any_re = re.compile(r"\b(?:class|interface|enum|record)\s+([A-Za-z_$][\w$]*)\b")
    match = any_re.search(masked)
    return match.group(1) if match else None


def _split_module_name(module_name: str | None) -> tuple[str | None, str | None]:
    if not module_name or not isinstance(module_name, str):
        return None, None
    if not re.fullmatch(r"[A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*)*", module_name):
        return None, None
    parts = module_name.split(".")
    if len(parts) == 1:
        return None, parts[0]
    return ".".join(parts[:-1]), parts[-1]


def _source_identity(source_code: str, module_name: str | None, class_name: str | None = None) -> dict[str, Any]:
    masked = _mask_java_source(source_code)
    src_pkg = _extract_package(source_code, masked)
    primary = _extract_primary_type(source_code, masked)
    module_pkg, module_cls = _split_module_name(module_name)

    if class_name and re.fullmatch(r"[A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*)*", class_name):
        cls_pkg, cls_name = _split_module_name(class_name)
    else:
        cls_pkg, cls_name = None, None

    package_name = src_pkg or cls_pkg or module_pkg
    simple_class_name = primary or cls_name or module_cls or "TargetModule"
    if simple_class_name == "target_module":
        simple_class_name = "TargetModule"
    fqcn = f"{package_name}.{simple_class_name}" if package_name else simple_class_name
    return {
        "package_name": package_name,
        "class_name": simple_class_name,
        "fully_qualified_class_name": fqcn,
        "masked_source": masked,
    }


def _path_for_java_file(root: Path, package_name: str | None, file_name: str) -> Path:
    file_path = _safe_relpath(file_name)
    if len(file_path.parts) > 1:
        return root / file_path
    current = root
    if package_name:
        current = current / Path(package_name.replace(".", "/"))
    return current / file_path


def _write_source_tree(workdir: Path, job: dict[str, Any], identity: dict[str, Any]) -> tuple[Path, Path]:
    source_root = workdir / "src" / "main" / "java"
    test_root = workdir / "src" / "test" / "java"
    source_root.mkdir(parents=True, exist_ok=True)
    test_root.mkdir(parents=True, exist_ok=True)

    source_code = job["source_code"]
    test_code = job["test_code"]

    source_file_name = job.get("source_file_name") or f"{identity['class_name']}.java"
    source_path = _path_for_java_file(source_root, identity.get("package_name"), source_file_name)
    source_path.parent.mkdir(parents=True, exist_ok=True)
    source_path.write_text(source_code, encoding="utf-8")

    test_pkg = _extract_package(test_code)
    default_test_name = f"{identity['class_name']}Test.java"
    test_file_name = job.get("test_file_name", default_test_name)
    test_path = _path_for_java_file(test_root, test_pkg, test_file_name)
    test_path.parent.mkdir(parents=True, exist_ok=True)
    test_path.write_text(test_code, encoding="utf-8")

    return source_path, test_path


def _dependency_xml(dep: Any) -> str:
    if isinstance(dep, str):
        parts = dep.strip().split(":")
        if len(parts) < 3:
            raise ValueError(f"dependency string must be groupId:artifactId:version[:scope], got: {dep}")
        group_id, artifact_id, version = parts[:3]
        scope = parts[3] if len(parts) >= 4 else None
    elif isinstance(dep, dict):
        group_id = dep.get("groupId") or dep.get("group_id")
        artifact_id = dep.get("artifactId") or dep.get("artifact_id")
        version = dep.get("version")
        scope = dep.get("scope")
        if not group_id or not artifact_id or not version:
            raise ValueError(f"dependency dict needs groupId/artifactId/version: {dep}")
    else:
        raise ValueError(f"unsupported dependency value: {dep!r}")

    scope_xml = f"\n      <scope>{scope}</scope>" if scope else ""
    return (
        "    <dependency>\n"
        f"      <groupId>{group_id}</groupId>\n"
        f"      <artifactId>{artifact_id}</artifactId>\n"
        f"      <version>{version}</version>"
        f"{scope_xml}\n"
        "    </dependency>"
    )


def _default_pom_xml(job: dict[str, Any], *, enable_coverage: bool) -> str:
    java_version = str(job.get("java_version", "17"))
    junit_version = str(job.get("junit_version", "5.10.2"))
    surefire_version = str(job.get("surefire_version", "3.2.5"))
    jacoco_version = str(job.get("jacoco_version", "0.8.12"))

    extra_deps = job.get("dependencies")
    if extra_deps is None:
        # Keep old field name tolerated by the Python executor; interpret Java values as Maven coordinates.
        extra_deps = job.get("requirements", [])
    if isinstance(extra_deps, (str, dict)):
        extra_deps = [extra_deps]

    deps_xml = [
        "    <dependency>\n"
        "      <groupId>org.junit.jupiter</groupId>\n"
        "      <artifactId>junit-jupiter</artifactId>\n"
        f"      <version>{junit_version}</version>\n"
        "      <scope>test</scope>\n"
        "    </dependency>"
    ]
    for dep in extra_deps or []:
        deps_xml.append(_dependency_xml(dep))

    plugins = [
        "      <plugin>\n"
        "        <groupId>org.apache.maven.plugins</groupId>\n"
        "        <artifactId>maven-surefire-plugin</artifactId>\n"
        f"        <version>{surefire_version}</version>\n"
        "        <configuration>\n"
        "          <useModulePath>false</useModulePath>\n"
        "        </configuration>\n"
        "      </plugin>"
    ]
    if enable_coverage:
        plugins.append(
            "      <plugin>\n"
            "        <groupId>org.jacoco</groupId>\n"
            "        <artifactId>jacoco-maven-plugin</artifactId>\n"
            f"        <version>{jacoco_version}</version>\n"
            "      </plugin>"
        )

    return f"""<project xmlns="http://maven.apache.org/POM/4.0.0"
         xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
         xsi:schemaLocation="http://maven.apache.org/POM/4.0.0 https://maven.apache.org/xsd/maven-4.0.0.xsd">
  <modelVersion>4.0.0</modelVersion>
  <groupId>mcp.generated</groupId>
  <artifactId>boundary-test-job</artifactId>
  <version>1.0-SNAPSHOT</version>
  <properties>
    <maven.compiler.release>{java_version}</maven.compiler.release>
    <project.build.sourceEncoding>UTF-8</project.build.sourceEncoding>
  </properties>
  <dependencies>
{chr(10).join(deps_xml)}
  </dependencies>
  <build>
    <plugins>
{chr(10).join(plugins)}
    </plugins>
  </build>
</project>
"""


def _write_pom(workdir: Path, job: dict[str, Any], *, enable_coverage: bool) -> Path:
    pom_text = job.get("pom_xml") or _default_pom_xml(job, enable_coverage=enable_coverage)
    path = workdir / "pom.xml"
    path.write_text(pom_text, encoding="utf-8")
    return path


def _write_extra_files(workdir: Path, extra_files: dict[str, Any]) -> None:
    if not extra_files:
        return
    for rel_name, content in extra_files.items():
        path = workdir / _safe_relpath(rel_name)
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            path.write_bytes(content)
        else:
            path.write_text(str(content), encoding="utf-8")


def _empty_summary() -> dict[str, int]:
    return {"collected": 0, "passed": 0, "failed": 0, "skipped": 0}


def _parse_surefire_reports(workdir: Path) -> dict[str, Any]:
    report_dir = workdir / SUREFIRE_DIR
    tests: list[dict[str, Any]] = []
    summary = _empty_summary()

    if not report_dir.exists():
        return {"summary": summary, "tests": tests, "available": False}

    for xml_path in sorted(report_dir.glob("TEST-*.xml")):
        try:
            root = ET.parse(xml_path).getroot()
        except Exception:
            continue
        suites = [root]
        if root.tag.endswith("testsuites"):
            suites = list(root)
        for suite in suites:
            for case in suite.findall("testcase"):
                classname = case.attrib.get("classname", "")
                name = case.attrib.get("name", "")
                nodeid = f"{classname}.{name}" if classname else name
                duration = round(float(case.attrib.get("time", "0") or 0.0), 6)
                failure = case.find("failure")
                error = case.find("error")
                skipped = case.find("skipped")
                item: dict[str, Any] = {"nodeid": nodeid, "outcome": "passed", "duration": duration}
                if skipped is not None:
                    item["outcome"] = "skipped"
                    item["message"] = _trim((skipped.attrib.get("message") or "") + "\n" + (skipped.text or ""), 4000)
                elif failure is not None or error is not None:
                    problem = failure if failure is not None else error
                    item["outcome"] = "failed"
                    item["message"] = _trim((problem.attrib.get("message") or "") + "\n" + (problem.text or ""), 8000)
                tests.append(item)

    summary["collected"] = len(tests)
    for item in tests:
        outcome = item.get("outcome")
        if outcome in summary:
            summary[outcome] += 1
    return {"summary": summary, "tests": tests, "available": True}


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


def _counter_metric(sourcefile: ET.Element | None, counter_type: str) -> dict[str, Any]:
    if sourcefile is None:
        return _metric(0, 0)
    for counter in sourcefile.findall("counter"):
        if counter.attrib.get("type") == counter_type:
            missed = int(counter.attrib.get("missed", "0") or 0)
            covered = int(counter.attrib.get("covered", "0") or 0)
            return _metric(covered, covered + missed)
    return _metric(0, 0)


def _extract_methods(source: str) -> list[dict[str, Any]]:
    masked = _mask_java_source(source)
    methods: list[dict[str, Any]] = []
    pattern = re.compile(
        r"(?:(?:public|protected|private|static|final|abstract|synchronized|native|strictfp|default)\s+)*"
        r"(?:(?:<[^;{}()]+>\s*)?"
        r"(?:[A-Za-z_$][\w$]*(?:\s*<[^;{}()]*>)?(?:\s*\[\s*\])?(?:\s*\.\s*[A-Za-z_$][\w$]*)*|void|int|long|double|float|boolean|char|byte|short)\s+)?"
        r"(?P<name>[A-Za-z_$][\w$]*)\s*\([^;{}()]*\)\s*(?:throws\s+[^{};]+)?\{",
        re.MULTILINE,
    )
    for match in pattern.finditer(masked):
        name = match.group("name")
        if name in {"if", "for", "while", "switch", "catch", "try", "synchronized", "else", "do"}:
            continue
        open_pos = masked.find("{", match.start(), match.end())
        close_pos = _find_matching_brace(masked, open_pos) if open_pos >= 0 else None
        if close_pos is None:
            continue
        start_line = _line_of_pos(source, match.start())
        end_line = _line_of_pos(source, close_pos)
        body_start = _line_of_pos(source, open_pos)
        body_lines = list(range(body_start, end_line + 1))
        methods.append({"name": name, "line": start_line, "end_line": end_line, "body_lines": body_lines})
    return methods


def _parse_literal(token: str) -> Any:
    t = token.strip()
    if t == "null":
        return None
    if t in {"true", "false"}:
        return t == "true"
    numeric = re.sub(r"[lLfFdD]$", "", t)
    try:
        if re.match(r"^[+-]?\d+$", numeric):
            return int(numeric)
        if re.match(r"^[+-]?(?:\d+\.\d*|\d*\.\d+)(?:[eE][+-]?\d+)?$", numeric) or re.match(r"^[+-]?\d+[eE][+-]?\d+$", numeric):
            return float(numeric)
    except Exception:
        return MISSING
    return MISSING


def _collect_boundary_points(source_code: str) -> list[dict[str, Any]]:
    """Collect source-level boundary points for coverage mapping."""
    masked = _mask_java_source(source_code)
    points: list[dict[str, Any]] = []
    lines = source_code.splitlines()
    masked_lines = masked.splitlines()

    compare_re = re.compile(r"(?:<=|>=|==|!=|<|>)")
    for idx, raw in enumerate(lines, start=1):
        mask_line = masked_lines[idx - 1] if idx - 1 < len(masked_lines) else raw
        stripped = mask_line.strip()
        if re.search(r"\bif\s*\(|\bwhile\s*\(", mask_line):
            points.append({"kind": "branch_boundary", "line": idx, "expr": raw.strip()})
        elif re.search(r"\bfor\s*\(", mask_line):
            points.append({"kind": "loop_boundary", "line": idx, "expr": raw.strip()})
        elif re.search(r"\bassert\b", mask_line):
            points.append({"kind": "assert_boundary", "line": idx, "expr": raw.strip()})
        elif re.search(r"\bthrow\b", mask_line):
            points.append({"kind": "raise_boundary", "line": idx, "expr": raw.strip()})

        if compare_re.search(mask_line) and re.search(r"\b\d+(?:\.\d+)?[lLfFdD]?\b|\bnull\b|\btrue\b|\bfalse\b", mask_line):
            points.append({"kind": "comparison_boundary", "line": idx, "expr": raw.strip()})
        if re.search(r"\[[^\]]*\]|\.\s*get\s*\(", mask_line):
            points.append({"kind": "index_boundary", "line": idx, "expr": raw.strip()})
        if re.search(r"(?:/|%)\s*[A-Za-z_$][\w$]*", mask_line):
            points.append({"kind": "zero_division_boundary", "line": idx, "expr": raw.strip()})
        if re.search(r"Collections\s*\.\s*(?:min|max)\s*\(|\.\s*iterator\s*\(\s*\)\s*\.\s*next\s*\(", mask_line):
            points.append({"kind": "empty_iterable_boundary", "line": idx, "expr": raw.strip()})

    seen = set()
    out = []
    for item in points:
        key = (item["kind"], item["line"], item["expr"])
        if key not in seen:
            seen.add(key)
            out.append(item)
    return out


def _read_jacoco_xml(workdir: Path) -> ET.Element | None:
    path = workdir / JACOCO_XML
    if not path.exists():
        return None
    try:
        return ET.parse(path).getroot()
    except Exception:
        return None


def _find_sourcefile_coverage(root: ET.Element | None, source_path: Path, class_name: str) -> tuple[str | None, ET.Element | None]:
    if root is None:
        return None, None
    target_name = source_path.name or f"{class_name}.java"
    candidates: list[tuple[str, ET.Element]] = []
    for package in root.findall("package"):
        package_name = package.attrib.get("name", "")
        for sf in package.findall("sourcefile"):
            name = sf.attrib.get("name", "")
            key = f"{package_name}/{name}" if package_name else name
            if name == target_name:
                candidates.append((key, sf))
    if candidates:
        return candidates[0]
    return None, None


def _line_coverage_map(sourcefile: ET.Element | None) -> dict[int, dict[str, int]]:
    out: dict[int, dict[str, int]] = {}
    if sourcefile is None:
        return out
    for line in sourcefile.findall("line"):
        nr = int(line.attrib.get("nr", "0") or 0)
        out[nr] = {
            "mi": int(line.attrib.get("mi", "0") or 0),
            "ci": int(line.attrib.get("ci", "0") or 0),
            "mb": int(line.attrib.get("mb", "0") or 0),
            "cb": int(line.attrib.get("cb", "0") or 0),
        }
    return out


def _compute_function_coverage(source_code: str, line_map: dict[int, dict[str, int]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    methods = _extract_methods(source_code)
    covered = 0
    details: list[dict[str, Any]] = []
    for method in methods:
        body_lines = set(method.get("body_lines") or [])
        covered_lines = sorted([line for line in body_lines if (line_map.get(line) or {}).get("ci", 0) > 0])
        is_covered = bool(covered_lines)
        if is_covered:
            covered += 1
        details.append(
            {
                "name": method.get("name"),
                "line": method.get("line"),
                "covered": is_covered,
                "covered_body_lines": covered_lines,
                "total_body_lines": len(body_lines),
            }
        )
    return _metric(covered, len(methods)), details


def _compute_boundary_coverage(source_code: str, line_map: dict[int, dict[str, int]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    points = _collect_boundary_points(source_code)
    covered_units = 0
    total_units = 0
    details: list[dict[str, Any]] = []

    for point in points:
        line = int(point["line"])
        cov = line_map.get(line, {"ci": 0, "mi": 0, "cb": 0, "mb": 0})
        branch_total = int(cov.get("cb", 0)) + int(cov.get("mb", 0))
        if branch_total:
            point_total = branch_total
            point_covered = int(cov.get("cb", 0))
            mode = "branch_arcs"
        else:
            point_total = 1
            point_covered = 1 if int(cov.get("ci", 0)) > 0 else 0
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
                "line_coverage": cov,
            }
        )
    return _metric(covered_units, total_units), details


def _build_coverage_report(
    *,
    coverage_enabled: bool,
    jacoco_root: ET.Element | None,
    workdir: Path,
    source_path: Path,
    module_name: str,
    source_code: str,
    class_name: str,
) -> dict[str, Any]:
    base: dict[str, Any] = {
        "enabled": coverage_enabled,
        "tool": "JaCoCo Maven Plugin",
        "report_file": JACOCO_XML,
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

    cov_key, sourcefile = _find_sourcefile_coverage(jacoco_root, source_path, class_name)
    if sourcefile is None:
        base["error"] = "JaCoCo XML was not generated or target source file was not found in coverage data"
        return base

    line_map = _line_coverage_map(sourcefile)
    statement_metric = _counter_metric(sourcefile, "LINE")
    branch_metric = _counter_metric(sourcefile, "BRANCH")
    function_metric, function_details = _compute_function_coverage(source_code, line_map)
    boundary_metric, boundary_details = _compute_boundary_coverage(source_code, line_map)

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
            "function_details": function_details,
            "boundary_details": boundary_details,
            "line_details": line_map,
        }
    )
    return base


def _coverage_percent_for_report(coverage: dict[str, Any], basis: str = "minimum") -> float | None:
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
    run_log: str,
    source_path: Path,
    test_path: Path,
    build_failed: bool,
    timed_out: bool,
    failed_tests: list[dict[str, Any]],
    maven_missing: bool,
) -> str:
    if maven_missing:
        return "environment_setup_failed"
    if timed_out:
        return "timeout"
    if build_failed:
        if "COMPILATION ERROR" in run_log or "Compilation failure" in run_log:
            normalized = run_log.replace("\\", "/")
            if "/src/test/java/" in normalized or test_path.name in normalized:
                return "test_code_error"
            if "/src/main/java/" in normalized or source_path.name in normalized:
                return "source_code_error"
            return "compilation_error"
        if "Could not resolve dependencies" in run_log or "Failed to collect dependencies" in run_log or "Could not find artifact" in run_log:
            return "dependency_or_installation_issue"
    if any("AssertionFailedError" in (t.get("message") or "") or "AssertionError" in (t.get("message") or "") for t in failed_tests):
        return "source_behavior_mismatch_or_wrong_oracle"
    if any("expected" in (t.get("message") or "").lower() and "throw" in (t.get("message") or "").lower() for t in failed_tests):
        return "missing_validation_in_source"
    if "ArithmeticException" in run_log or "/ by zero" in run_log:
        return "unhandled_zero_division_boundary"
    if "ArrayIndexOutOfBoundsException" in run_log or "IndexOutOfBoundsException" in run_log:
        return "unhandled_index_boundary"
    if "NullPointerException" in run_log:
        return "null_handling_issue"
    if "ClassNotFoundException" in run_log or "NoClassDefFoundError" in run_log:
        return "missing_dependency_or_file"
    return "unknown"


def _build_suggestions(root_cause: str, run_log: str, failed_tests: list[dict[str, Any]]) -> list[str]:
    suggestions: list[str] = []
    if root_cause == "environment_setup_failed":
        suggestions.append("Java 执行环境未就绪；请确认服务器安装了 JDK 与 Maven，并且 mvn 在 PATH 中。")
    elif root_cause == "dependency_or_installation_issue":
        suggestions.append("Maven 依赖解析失败；检查 dependencies/pom_xml、仓库网络、版本号是否可用。")
    elif root_cause == "timeout":
        suggestions.append("测试执行超时；检查死循环、过大输入、阻塞 I/O，或适度调大 timeout_seconds。")
    elif root_cause == "test_code_error":
        suggestions.append("失败更像是 JUnit 测试代码问题；先修复测试语法、导入、包名或断言构造。")
    elif root_cause == "source_code_error":
        suggestions.append("源代码编译失败；先修复 Java 源码语法、包名、类名或缺失依赖。")
    elif root_cause == "compilation_error":
        suggestions.append("Java 编译失败；查看 Maven compilation error，确认源码与测试包名/类名匹配。")
    elif root_cause == "missing_dependency_or_file":
        suggestions.append("缺少依赖或额外文件；补齐 dependencies、pom_xml 或 extra_files。")
    elif root_cause == "source_behavior_mismatch_or_wrong_oracle":
        suggestions.append("至少一个断言失败；逐条核对边界条件、预期值推导、以及源代码真实行为。")
    elif root_cause == "missing_validation_in_source":
        suggestions.append("某些边界输入应抛异常但实际未抛；建议补充输入校验和明确异常分支。")
    elif root_cause == "unhandled_zero_division_boundary":
        suggestions.append("存在除零边界未处理；建议在除法/取模前检查分母。")
    elif root_cause == "unhandled_index_boundary":
        suggestions.append("存在空数组/短集合边界未处理；建议在下标访问或 get 前检查长度。")
    elif root_cause == "null_handling_issue":
        suggestions.append("存在 null 边界处理问题；建议明确参数 null 约束并增加防御式分支。")
    else:
        suggestions.append("无法唯一定位根因；建议优先查看失败用例的 traceback/stacktrace 与 Maven 日志。")

    for item in failed_tests[:5]:
        msg = item.get("message", "")
        if msg:
            suggestions.append(f"重点检查失败用例 {item['nodeid']}：{_trim(msg, 400)}")
    return suggestions


def _coverage_suggestions(coverage: dict[str, Any]) -> list[str]:
    if not coverage.get("enabled"):
        return []
    if not coverage.get("available"):
        return ["覆盖率报告未生成或未匹配到目标类；检查测试是否执行目标代码，以及 JaCoCo 配置是否生效。"]

    suggestions: list[str] = []
    summary = coverage.get("summary") or {}
    for name, cn in (("statement", "语句/行"), ("branch", "分支"), ("function", "方法"), ("boundary", "边界")):
        metric = summary.get(name) or {}
        percent = metric.get("percent")
        if percent is not None and percent < 100:
            suggestions.append(f"{cn}覆盖率为 {metric.get('percent_display')}；建议补齐未覆盖的 {cn} 用例。")

    uncovered_boundaries = [x for x in coverage.get("boundary_details", []) if not x.get("covered")]
    for item in uncovered_boundaries[:5]:
        suggestions.append(f"未完全覆盖边界点：line {item.get('line')}，kind={item.get('kind')}，expr={item.get('expr')}。")
    return suggestions


def _dedupe_strings(items: list[str]) -> list[str]:
    seen = set()
    out = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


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
    coverage_percent = _coverage_percent_for_report(coverage, basis=coverage_basis)
    coverage_enabled = bool((coverage or {}).get("enabled"))
    if coverage_enabled:
        coverage_ok = coverage_percent is not None and coverage_percent >= min_coverage_percent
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


@mcp.tool()
def run_java_test_job(job_json: Any = None, value: Any = None, tool: Any = None) -> dict[str, Any]:
    """
    Run Java/JUnit tests in a fresh Maven project.

    Expected job schema:
    {
      "module_name": "com.example.Calculator",
      "class_name": "com.example.Calculator",
      "source_code": "...",
      "test_code": "...",
      "source_file_name": "Calculator.java",
      "test_file_name": "CalculatorTest.java",
      "dependencies": ["org.assertj:assertj-core:3.25.3:test"],
      "pom_xml": null,
      "extra_files": {},
      "timeout_seconds": 60,
      "keep_artifacts": false,

      "enable_coverage": true,
      "report_mode": "compact",
      "coverage_basis": "minimum",
      "min_coverage_percent": 100.0,
      "include_details": false,
      "java_version": "17"
    }

    n8n-compatible forms are also supported:
    {"job_json": "..."}, {"value": {"job_json": "..."}}, or direct fields inside value.
    """
    _ = tool
    args = _extract_value_args(value)
    raw_job = args.get("job_json", job_json)
    if raw_job is None and (args.get("source_code") is not None or args.get("test_code") is not None):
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
            'or {"value": "{\\"job_json\\": \\"...\\"}"} '
            'or {"value": {"module_name": "...", "source_code": "...", "test_code": "..."}}'
        )

    if not isinstance(job.get("source_code"), str) or not job["source_code"].strip():
        raise ValueError("source_code is required")
    if not isinstance(job.get("test_code"), str) or not job["test_code"].strip():
        raise ValueError("test_code is required")

    module_name = str(job.get("module_name") or job.get("class_name") or "TargetModule")
    identity = _source_identity(job["source_code"], module_name, job.get("class_name"))
    timeout_seconds = int(job.get("timeout_seconds", 60))
    keep_artifacts = bool(job.get("keep_artifacts", False))
    enable_coverage = bool(job.get("enable_coverage", True))
    report_mode = str(job.get("report_mode", "compact")).lower()
    include_details = bool(job.get("include_details", False))
    coverage_basis = str(job.get("coverage_basis", "minimum")).lower()
    min_coverage_percent = float(job.get("min_coverage_percent", 100.0))

    # === 一劳永逸修复：硬编码 Maven 完整绝对路径 + 强制 PATH（解决 venv 问题）===
    maven_cmd = str(job.get("maven_cmd", r"C:\ProgramData\chocolatey\lib\maven\apache-maven-3.9.15\bin\mvn.cmd"))

    workdir = Path(tempfile.mkdtemp(prefix="mcp_junit_"))
    try:
        source_path, test_path = _write_source_tree(workdir, job, identity)
        _write_extra_files(workdir, job.get("extra_files", {}) or {})
        _write_pom(workdir, job, enable_coverage=enable_coverage)

        env = os.environ.copy()
        env["MAVEN_OPTS"] = str(job.get("maven_opts", env.get("MAVEN_OPTS", ""))).strip()

        # 额外保障：强制把 Maven 目录加入 PATH（防止 venv 干扰）
        maven_bin_dir = r"C:\ProgramData\chocolatey\lib\maven\apache-maven-3.9.15\bin"
        env["PATH"] = maven_bin_dir + ";" + env.get("PATH", "")

        if enable_coverage:
            cmd = [
                maven_cmd,
                "-q",
                f"org.jacoco:jacoco-maven-plugin:{job.get('jacoco_version', '0.8.12')}:prepare-agent",
                "test",
                f"org.jacoco:jacoco-maven-plugin:{job.get('jacoco_version', '0.8.12')}:report",
            ]
        else:
            cmd = [maven_cmd, "-q", "test"]

        run = _run_cmd(cmd, cwd=workdir, env=env, timeout_seconds=timeout_seconds)
        surefire = _parse_surefire_reports(workdir)
        summary = surefire.get("summary", _empty_summary())
        tests = surefire.get("tests", [])
        failed_tests = [t for t in tests if t.get("outcome") == "failed"]
        run_log = (run.get("stdout", "") or "") + "\n" + (run.get("stderr", "") or "")

        jacoco_root = _read_jacoco_xml(workdir)
        coverage = _build_coverage_report(
            coverage_enabled=enable_coverage,
            jacoco_root=jacoco_root,
            workdir=workdir,
            source_path=source_path,
            module_name=identity["fully_qualified_class_name"],
            source_code=job["source_code"],
            class_name=identity["class_name"],
        )

        build_failed = run.get("returncode") not in (0, None)
        root_cause = _classify_root_cause(
            run_log=run_log,
            source_path=source_path,
            test_path=test_path,
            build_failed=bool(build_failed),
            timed_out=bool(run.get("timed_out")),
            failed_tests=failed_tests,
            maven_missing=bool(run.get("not_found")),
        )
        suggestions = _build_suggestions(root_cause, run_log, failed_tests)
        passed = run.get("returncode") == 0 and not run.get("timed_out")

        if passed:
            final_suggestions = ["所有断言通过；从执行结果看，当前 Java 源码满足本轮单元测试目标。"]
            final_suggestions.extend(_coverage_suggestions(coverage))
        else:
            final_suggestions = suggestions

        details = {
            "status": "passed" if passed else "failed",
            "assertion_target_met": passed,
            "phase": "maven_test",
            "exit_code": run.get("returncode"),
            "run": run,
            "summary": summary,
            "tests": tests,
            "coverage": coverage,
            "root_cause": root_cause,
            "suggestions": final_suggestions,
            "java": {
                "module_name": module_name,
                "package_name": identity.get("package_name"),
                "class_name": identity.get("class_name"),
                "fully_qualified_class_name": identity.get("fully_qualified_class_name"),
                "source_file": str(source_path.relative_to(workdir)).replace(os.sep, "/"),
                "test_file": str(test_path.relative_to(workdir)).replace(os.sep, "/"),
            },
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
    routes=[Mount("/mcp", app=mcp.streamable_http_app())],
    lifespan=lifespan,
)


if __name__ == "__main__":
    uvicorn.run(
        app,
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "8004")),
    )
