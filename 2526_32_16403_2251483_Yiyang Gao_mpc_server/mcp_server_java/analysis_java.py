import contextlib
import json
import os
import re
from typing import Any

import uvicorn
from mcp.server.fastmcp import FastMCP
from starlette.applications import Starlette
from starlette.routing import Mount

mcp = FastMCP(
    name="Boundary Analysis MCP",
    instructions="Analyze Java code structure for boundary-focused unit testing.",
    stateless_http=True,
    json_response=True,
    streamable_http_path="/",
)

MISSING = object()

JAVA_KEYWORDS = {
    "abstract", "assert", "boolean", "break", "byte", "case", "catch", "char", "class",
    "const", "continue", "default", "do", "double", "else", "enum", "extends", "final",
    "finally", "float", "for", "goto", "if", "implements", "import", "instanceof", "int",
    "interface", "long", "native", "new", "package", "private", "protected", "public",
    "return", "short", "static", "strictfp", "super", "switch", "synchronized", "this",
    "throw", "throws", "transient", "try", "void", "volatile", "while", "record", "sealed",
    "permits", "non", "var", "yield",
}

CONTROL_KEYWORDS = {"if", "for", "while", "switch", "catch", "try", "do", "else", "synchronized"}
PRIMITIVE_TYPES = {"byte", "short", "int", "long", "float", "double", "boolean", "char", "void"}
MODIFIERS = {
    "public", "protected", "private", "static", "final", "abstract", "synchronized",
    "native", "strictfp", "default", "transient", "volatile", "sealed", "non-sealed",
}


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
    Extract real tool arguments from n8n / MCP wrapper shapes.

    Supported examples:
    1. {"value": {"source_code": "...", "module_name": "..."}, "tool": "..."}
    2. {"value": "{\"source_code\":\"...\"}", "tool": "..."}
    3. [{"value": "{\"source_code\":\"...\"}", "tool": "..."}]
    4. {"source_code": "...", "module_name": "..."}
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


def _dedupe(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen = set()
    out = []
    for item in items:
        key = json.dumps(item, sort_keys=True, ensure_ascii=False, default=str)
        if key not in seen:
            seen.add(key)
            out.append(item)
    return out


def _mask_java_source(source: str) -> str:
    """Mask comments and string/char literals while preserving indices and newlines."""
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


def _extract_package(source: str, masked: str) -> str | None:
    match = re.search(r"(?m)^\s*package\s+([A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*)*)\s*;", masked)
    if not match:
        return None
    return match.group(1)


def _extract_javadoc_before(source: str, pos: int) -> str | None:
    prefix = source[:pos].rstrip()
    if not prefix.endswith("*/"):
        return None
    start = prefix.rfind("/**")
    if start == -1:
        return None
    between = prefix[start:]
    if "*/" not in between:
        return None
    body = between[3:-2]
    lines = []
    for line in body.splitlines():
        cleaned = re.sub(r"^\s*\* ?", "", line).strip()
        if cleaned:
            lines.append(cleaned)
    return "\n".join(lines) if lines else None


def _extract_annotations_before(source: str, pos: int) -> list[str]:
    prefix = source[:pos]
    lines = prefix.splitlines()
    annotations: list[str] = []
    for line in reversed(lines[-12:]):
        s = line.strip()
        if not s:
            continue
        if s.startswith("@"):
            annotations.insert(0, s)
            continue
        if s.startswith("*") or s.startswith("/**") or s.endswith("*/"):
            continue
        break
    return annotations


def _extract_classes(source: str, masked: str, *, include_docstrings: bool, include_decorators: bool) -> list[dict[str, Any]]:
    classes: list[dict[str, Any]] = []
    pattern = re.compile(
        r"\b(?P<kind>class|interface|enum|record)\s+(?P<name>[A-Za-z_$][\w$]*)\b[^;{}]*\{",
        re.MULTILINE,
    )
    for match in pattern.finditer(masked):
        name = match.group("name")
        if name in JAVA_KEYWORDS:
            continue
        open_pos = masked.find("{", match.start(), match.end())
        close_pos = _find_matching_brace(masked, open_pos) if open_pos >= 0 else None
        item: dict[str, Any] = {
            "name": name,
            "kind": match.group("kind"),
            "lineno": _line_of_pos(source, match.start()),
            "end_lineno": _line_of_pos(source, close_pos) if close_pos is not None else None,
            "_start_pos": match.start(),
            "_open_pos": open_pos,
            "_end_pos": close_pos,
            "methods": [],
        }
        header = masked[max(0, match.start() - 120):match.start()]
        item["visibility"] = _visibility_from_prefix(header)
        item["is_static"] = bool(re.search(r"\bstatic\b", header))
        if include_docstrings:
            item["docstring"] = _extract_javadoc_before(source, match.start())
        if include_decorators:
            item["decorators"] = _extract_annotations_before(source, match.start())
        classes.append(item)
    return classes


def _visibility_from_prefix(prefix: str) -> str | None:
    found = re.findall(r"\b(public|protected|private)\b", prefix)
    return found[-1] if found else None


def _nearest_owner_class(method_start: int, classes: list[dict[str, Any]]) -> dict[str, Any] | None:
    candidates = []
    for cls in classes:
        start = cls.get("_open_pos")
        end = cls.get("_end_pos")
        if isinstance(start, int) and isinstance(end, int) and start < method_start < end:
            candidates.append(cls)
    if not candidates:
        return None
    return min(candidates, key=lambda c: int(c.get("_end_pos", 10**12)) - int(c.get("_open_pos", 0)))


def _split_top_level(text: str, sep: str = ",") -> list[str]:
    parts = []
    current = []
    depth_angle = depth_paren = depth_bracket = 0
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "<":
            depth_angle += 1
        elif ch == ">" and depth_angle:
            depth_angle -= 1
        elif ch == "(":
            depth_paren += 1
        elif ch == ")" and depth_paren:
            depth_paren -= 1
        elif ch == "[":
            depth_bracket += 1
        elif ch == "]" and depth_bracket:
            depth_bracket -= 1
        elif ch == sep and depth_angle == depth_paren == depth_bracket == 0:
            parts.append("".join(current).strip())
            current = []
            i += 1
            continue
        current.append(ch)
        i += 1
    tail = "".join(current).strip()
    if tail:
        parts.append(tail)
    return parts


def _collect_parameters(params_text: str) -> list[dict[str, Any]]:
    params: list[dict[str, Any]] = []
    for raw in _split_top_level(params_text):
        text = re.sub(r"@[A-Za-z_$][\w$]*(?:\([^)]*\))?\s*", "", raw).strip()
        if not text:
            continue
        text = re.sub(r"\b(final|volatile)\b\s*", "", text).strip()
        # Normalize `String args[]` and varargs.
        match = re.match(r"(?P<type>.+?)\s+(?P<name>[A-Za-z_$][\w$]*)(?P<array>\s*\[\s*\])?$", text)
        if not match:
            continue
        name = match.group("name")
        typ = (match.group("type") or "").strip()
        if match.group("array"):
            typ = f"{typ}[]"
        is_varargs = "..." in typ
        typ = typ.replace("...", "[]").strip()
        params.append(
            {
                "name": name,
                "kind": "VAR_POSITIONAL" if is_varargs else "PARAMETER",
                "annotation": typ,
                "type": typ,
                "default": None,
            }
        )
    return params


def _extract_methods(
    source: str,
    masked: str,
    classes: list[dict[str, Any]],
    *,
    include_docstrings: bool,
    include_decorators: bool,
) -> list[dict[str, Any]]:
    methods: list[dict[str, Any]] = []
    # The regex intentionally focuses on common method/constructor declarations.
    pattern = re.compile(
        r"(?P<prefix>(?:@[A-Za-z_$][\w$]*(?:\([^)]*\))?\s*)*"
        r"(?:(?:public|protected|private|static|final|abstract|synchronized|native|strictfp|default)\s+)*)"
        r"(?:(?P<type><[^;{}()]+>\s*)?"
        r"(?P<ret>[A-Za-z_$][\w$]*(?:\s*<[^;{}()]*>)?(?:\s*\[\s*\])?(?:\s*\.\s*[A-Za-z_$][\w$]*)*|void|int|long|double|float|boolean|char|byte|short)\s+)?"
        r"(?P<name>[A-Za-z_$][\w$]*)\s*\((?P<params>[^;{}()]*)\)\s*(?:throws\s+[^{};]+)?\{",
        re.MULTILINE,
    )
    for match in pattern.finditer(masked):
        name = match.group("name")
        if name in CONTROL_KEYWORDS or name in JAVA_KEYWORDS - {"record"}:
            continue
        open_pos = masked.find("{", match.start(), match.end())
        close_pos = _find_matching_brace(masked, open_pos) if open_pos >= 0 else None
        if close_pos is None:
            continue
        owner = _nearest_owner_class(match.start(), classes)
        ret = (match.group("ret") or "").strip() or None
        # Constructors are valid only when their name equals the owner class and no return type exists.
        if ret is None and (owner is None or owner.get("name") != name):
            continue
        params = _collect_parameters(match.group("params") or "")
        visibility = _visibility_from_prefix(match.group("prefix") or "")
        is_static = bool(re.search(r"\bstatic\b", match.group("prefix") or ""))
        qualified_name = f"{owner['name']}.{name}" if owner else name
        item: dict[str, Any] = {
            "name": name,
            "qualified_name": qualified_name,
            "owner_class": owner.get("name") if owner else None,
            "is_constructor": ret is None,
            "is_static": is_static,
            "visibility": visibility,
            "parameters": params,
            "returns": ret,
            "return_type": ret,
            "lineno": _line_of_pos(source, match.start()),
            "end_lineno": _line_of_pos(source, close_pos),
            "_start_pos": match.start(),
            "_open_pos": open_pos,
            "_end_pos": close_pos,
        }
        if include_docstrings:
            item["docstring"] = _extract_javadoc_before(source, match.start())
        if include_decorators:
            item["decorators"] = _extract_annotations_before(source, match.start())
        methods.append(item)
    return methods


def _param_refs_text(text: str, params: set[str]) -> list[str]:
    refs = [p for p in params if re.search(rf"(?<![A-Za-z0-9_$]){re.escape(p)}(?![A-Za-z0-9_$])", text)]
    return sorted(refs)


def _parse_literal(token: str) -> Any:
    t = token.strip()
    while t.startswith("(") and t.endswith(")"):
        t = t[1:-1].strip()
    if t == "null":
        return None
    if t == "true":
        return True
    if t == "false":
        return False
    if len(t) >= 2 and ((t[0] == '"' and t[-1] == '"') or (t[0] == "'" and t[-1] == "'")):
        return t[1:-1]
    numeric = re.sub(r"[lLfFdD]$", "", t)
    try:
        if re.match(r"^[+-]?\d+$", numeric):
            return int(numeric)
        if re.match(r"^[+-]?(?:\d+\.\d*|\d*\.\d+)(?:[eE][+-]?\d+)?$", numeric) or re.match(r"^[+-]?\d+[eE][+-]?\d+$", numeric):
            return float(numeric)
    except Exception:
        return MISSING
    return MISSING


def _is_literal_token(token: str) -> bool:
    return _parse_literal(token) is not MISSING


def _operator_name(op: str) -> str:
    return {
        "<": "LT",
        "<=": "LTE",
        ">": "GT",
        ">=": "GTE",
        "==": "EQ",
        "!=": "NE",
    }.get(op, op)


def _invert_operator(op: str) -> str:
    return {"<": ">", "<=": ">=", ">": "<", ">=": "<=", "==": "==", "!=": "!="}.get(op, op)


def _numeric_focus_values(value: int | float) -> list[Any]:
    if isinstance(value, bool):
        return [False, True]
    if isinstance(value, int):
        return [value - 1, value, value + 1]
    if isinstance(value, float):
        return [round(value - 0.1, 10), value, round(value + 0.1, 10)]
    return [value]


def _length_param(expr: str, params: set[str]) -> str | None:
    e = expr.strip()
    for p in params:
        if re.fullmatch(rf"{re.escape(p)}\s*\.\s*(?:length|size)\s*\(\s*\)", e):
            return p
        if re.fullmatch(rf"{re.escape(p)}\s*\.\s*length", e):
            return p
    return None


def _build_compare_boundary(left: str, op: str, right: str, params: set[str], lineno: int) -> dict[str, Any] | None:
    left = left.strip()
    right = right.strip()
    left_lit = _parse_literal(left)
    right_lit = _parse_literal(right)

    left_refs = _param_refs_text(left, params)
    right_refs = _param_refs_text(right, params)

    if left_lit is not MISSING and right_lit is MISSING:
        left, right = right, left
        op = _invert_operator(op)
        left_lit, right_lit = right_lit, left_lit
        left_refs, right_refs = right_refs, left_refs

    expr = f"{left} {op} {right}"

    len_param = _length_param(left, params)
    if len_param and isinstance(right_lit, int):
        return {
            "kind": "length_threshold",
            "parameter": len_param,
            "operator": _operator_name(op),
            "threshold": right_lit,
            "focus_lengths": [max(0, right_lit - 1), right_lit, right_lit + 1],
            "lineno": lineno,
            "expr": expr,
        }

    if len(left_refs) == 1 and right_lit is not MISSING:
        param = left_refs[0]
        value = right_lit
        if value is None:
            return {
                "kind": "none_check",
                "parameter": param,
                "operator": _operator_name(op),
                "focus_values": [None, "NON_NULL_SAMPLE"],
                "lineno": lineno,
                "expr": expr,
            }
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return {
                "kind": "numeric_threshold",
                "parameter": param,
                "operator": _operator_name(op),
                "threshold": value,
                "focus_values": _numeric_focus_values(value),
                "lineno": lineno,
                "expr": expr,
            }
        if isinstance(value, (str, bool)):
            return {
                "kind": "literal_comparison",
                "parameter": param,
                "operator": _operator_name(op),
                "literal": value,
                "focus_values": [value],
                "lineno": lineno,
                "expr": expr,
            }

    return None


def _truthiness_boundary(condition: str, params: set[str], lineno: int) -> dict[str, Any] | None:
    cond = condition.strip()
    for p in params:
        if re.fullmatch(rf"{re.escape(p)}", cond):
            return {
                "kind": "truthiness",
                "parameter": p,
                "focus_false_values": [False],
                "focus_true_values": [True],
                "lineno": lineno,
                "expr": cond,
            }
        if re.fullmatch(rf"!\s*{re.escape(p)}", cond):
            return {
                "kind": "truthiness",
                "parameter": p,
                "focus_false_values": [False],
                "focus_true_values": [True],
                "lineno": lineno,
                "expr": cond,
            }
    return None


def _extract_conditions_from_line(line: str) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for keyword in ("if", "while"):
        idx = 0
        while True:
            m = re.search(rf"\b{keyword}\s*\(", line[idx:])
            if not m:
                break
            start = idx + m.end() - 1
            depth = 0
            end = None
            for j in range(start, len(line)):
                if line[j] == "(":
                    depth += 1
                elif line[j] == ")":
                    depth -= 1
                    if depth == 0:
                        end = j
                        break
            if end is None:
                break
            out.append((keyword, line[start + 1:end].strip()))
            idx = end + 1
    return out


_COMPARE_RE = re.compile(
    r"(?P<left>[A-Za-z_$][\w$]*(?:\s*\.\s*[A-Za-z_$][\w$]*(?:\s*\(\s*\))?)*(?:\s*\[\s*\])?|[+-]?\d+(?:\.\d+)?[lLfFdD]?|null|true|false|'[^']*'|\"[^\"]*\")"
    r"\s*(?P<op><=|>=|==|!=|<|>)\s*"
    r"(?P<right>[A-Za-z_$][\w$]*(?:\s*\.\s*[A-Za-z_$][\w$]*(?:\s*\(\s*\))?)*(?:\s*\[\s*\])?|[+-]?\d+(?:\.\d+)?[lLfFdD]?|null|true|false|'[^']*'|\"[^\"]*\")"
)


def _collect_boundaries_for_method(method: dict[str, Any], source: str, masked: str) -> list[dict[str, Any]]:
    params = {p["name"] for p in method.get("parameters", [])}
    if not params:
        return []

    source_lines = source.splitlines()
    masked_lines = masked.splitlines()
    boundaries: list[dict[str, Any]] = []
    start = int(method.get("lineno") or 1)
    end = int(method.get("end_lineno") or start)

    for lineno in range(start, min(end, len(source_lines)) + 1):
        raw = source_lines[lineno - 1]
        mask_line = masked_lines[lineno - 1] if lineno - 1 < len(masked_lines) else raw

        for _, cond in _extract_conditions_from_line(mask_line):
            item = _truthiness_boundary(cond, params, lineno)
            if item:
                boundaries.append(item)

        for match in _COMPARE_RE.finditer(raw):
            # Ignore comparisons that were inside comments / literals in the masked line.
            op_start = match.start("op")
            op_end = match.end("op")
            if op_end <= len(mask_line) and not mask_line[op_start:op_end].strip():
                continue
            item = _build_compare_boundary(
                match.group("left"),
                match.group("op"),
                match.group("right"),
                params,
                lineno,
            )
            if item:
                boundaries.append(item)

        # String/object equality common in Java: value.equals("x") or Objects.equals(value, "x").
        for p in params:
            for m in re.finditer(rf"\b{re.escape(p)}\s*\.\s*equals\s*\((?P<lit>[^,)]+)\)", raw):
                lit = _parse_literal(m.group("lit"))
                if lit is not MISSING:
                    boundaries.append(
                        {
                            "kind": "literal_comparison" if lit is not None else "none_check",
                            "parameter": p,
                            "operator": "EQ",
                            "literal": lit,
                            "focus_values": [lit] if lit is not None else [None, "NON_NULL_SAMPLE"],
                            "lineno": lineno,
                            "expr": m.group(0),
                        }
                    )
            obj_eq = re.search(rf"\bObjects\s*\.\s*equals\s*\(\s*{re.escape(p)}\s*,\s*(?P<lit>[^,)]+)\)", raw)
            if obj_eq:
                lit = _parse_literal(obj_eq.group("lit"))
                if lit is not MISSING:
                    boundaries.append(
                        {
                            "kind": "literal_comparison" if lit is not None else "none_check",
                            "parameter": p,
                            "operator": "EQ",
                            "literal": lit,
                            "focus_values": [lit] if lit is not None else [None, "NON_NULL_SAMPLE"],
                            "lineno": lineno,
                            "expr": obj_eq.group(0),
                        }
                    )

    return _dedupe(boundaries)


def _collect_control_ir_for_method(method: dict[str, Any], source: str, masked: str) -> list[dict[str, Any]]:
    params = {p["name"] for p in method.get("parameters", [])}
    source_lines = source.splitlines()
    masked_lines = masked.splitlines()
    ir: list[dict[str, Any]] = []
    start = int(method.get("lineno") or 1)
    end = int(method.get("end_lineno") or start)

    for lineno in range(start, min(end, len(source_lines)) + 1):
        raw = source_lines[lineno - 1].strip()
        mask_line = masked_lines[lineno - 1] if lineno - 1 < len(masked_lines) else raw

        for keyword, cond in _extract_conditions_from_line(mask_line):
            ir.append(
                {
                    "type": "branch",
                    "keyword": keyword,
                    "lineno": lineno,
                    "expr": cond,
                    "parameters": _param_refs_text(cond, params),
                }
            )
        if re.search(r"\bassert\b", mask_line):
            expr = re.sub(r".*\bassert\s+", "", raw).rstrip(";").strip()
            ir.append({"type": "assert", "lineno": lineno, "expr": expr, "parameters": _param_refs_text(expr, params)})
        if re.search(r"\bthrow\b", mask_line):
            exc = _extract_throw_exception(raw)
            ir.append({"type": "raise", "lineno": lineno, "exception": exc, "expr": raw})
    return _dedupe(ir)


def _extract_throw_exception(line: str) -> str | None:
    m = re.search(r"\bthrow\s+new\s+([A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*)*)", line)
    if m:
        return m.group(1)
    m = re.search(r"\bthrow\s+([A-Za-z_$][\w$]*)", line)
    return m.group(1) if m else None


def _collect_raises_for_method(method: dict[str, Any], source: str, masked: str) -> list[dict[str, Any]]:
    source_lines = source.splitlines()
    masked_lines = masked.splitlines()
    raises: list[dict[str, Any]] = []
    start = int(method.get("lineno") or 1)
    end = int(method.get("end_lineno") or start)
    for lineno in range(start, min(end, len(source_lines)) + 1):
        mask_line = masked_lines[lineno - 1] if lineno - 1 < len(masked_lines) else source_lines[lineno - 1]
        if re.search(r"\bthrow\b", mask_line):
            raw = source_lines[lineno - 1].strip()
            raises.append({"exception": _extract_throw_exception(raw), "lineno": lineno, "expr": raw})
    return _dedupe(raises)


def _collect_risk_points_for_method(method: dict[str, Any], source: str, masked: str) -> list[dict[str, Any]]:
    params = {p["name"] for p in method.get("parameters", [])}
    source_lines = source.splitlines()
    masked_lines = masked.splitlines()
    risks: list[dict[str, Any]] = []
    start = int(method.get("lineno") or 1)
    end = int(method.get("end_lineno") or start)

    for lineno in range(start, min(end, len(source_lines)) + 1):
        raw = source_lines[lineno - 1].strip()
        mask_line = masked_lines[lineno - 1] if lineno - 1 < len(masked_lines) else raw
        for p in params:
            if re.search(rf"(?:/|%)\s*{re.escape(p)}\b", mask_line):
                risks.append(
                    {
                        "kind": "zero_division_risk",
                        "parameters": [p],
                        "lineno": lineno,
                        "expr": raw,
                        "note": "right operand participates in division/modulo; cover zero-like values",
                    }
                )
            if re.search(rf"\b{re.escape(p)}\s*\[", mask_line) or re.search(rf"\b{re.escape(p)}\s*\.\s*get\s*\(", mask_line):
                risks.append(
                    {
                        "kind": "index_access_risk",
                        "parameters": [p],
                        "lineno": lineno,
                        "expr": raw,
                        "note": "array/list access may fail on empty / short sequences",
                    }
                )
            if re.search(rf"\b(Collections\s*\.\s*(?:min|max)\s*\(\s*{re.escape(p)}|{re.escape(p)}\s*\.\s*iterator\s*\(\s*\)\s*\.\s*next\s*\()", mask_line):
                risks.append(
                    {
                        "kind": "empty_iterable_risk",
                        "parameters": [p],
                        "lineno": lineno,
                        "expr": raw,
                        "note": "min/max/iterator.next may fail on empty iterables",
                    }
                )
    return _dedupe(risks)


def _build_test_hints(boundaries: list[dict[str, Any]], risks: list[dict[str, Any]], raises: list[dict[str, Any]]) -> list[str]:
    hints: list[str] = []
    for item in boundaries:
        kind = item.get("kind")
        if kind == "numeric_threshold":
            hints.append(f"Cover {item['parameter']} around threshold {item['threshold']} (before / equal / after).")
        elif kind == "length_threshold":
            hints.append(f"Cover lengths of {item['parameter']} around {item['threshold']} (n-1 / n / n+1).")
        elif kind == "none_check":
            hints.append(f"Cover {item['parameter']} for null and non-null.")
        elif kind == "truthiness":
            hints.append(f"Cover true and false values for {item['parameter']}.")
        elif kind == "literal_comparison":
            hints.append(f"Cover matching and non-matching literals for {item['parameter']}.")

    for item in risks:
        if item.get("kind") == "zero_division_risk":
            hints.append("Cover divisor equal to zero and near-zero cases.")
        elif item.get("kind") == "index_access_risk":
            hints.append("Cover empty and short array/list access.")
        elif item.get("kind") == "empty_iterable_risk":
            hints.append("Cover empty iterable for min/max/iterator.next style operations.")

    for item in raises:
        if item.get("exception"):
            hints.append(f"Assert thrown exception path for {item['exception']}.")

    return sorted(set(hints))


def _analyze_method(
    method: dict[str, Any],
    source: str,
    masked: str,
    *,
    include_control_ir: bool,
    include_test_hints: bool,
) -> dict[str, Any]:
    boundaries = _collect_boundaries_for_method(method, source, masked)
    risks = _collect_risk_points_for_method(method, source, masked)
    raises = _collect_raises_for_method(method, source, masked)

    result = {k: v for k, v in method.items() if not k.startswith("_")}
    result["boundary_conditions"] = boundaries
    result["risk_points"] = risks
    result["raises"] = raises
    result["is_async"] = False

    if include_control_ir:
        result["control_ir"] = _collect_control_ir_for_method(method, source, masked)
    if include_test_hints:
        result["test_hints"] = _build_test_hints(boundaries, risks, raises)
    return result


def _build_summary(functions: list[dict[str, Any]], classes: list[dict[str, Any]]) -> dict[str, Any]:
    method_count = sum(len(cls.get("methods", [])) for cls in classes)
    all_methods = [method for cls in classes for method in cls.get("methods", [])]
    boundary_count = sum(len(fn.get("boundary_conditions", [])) for fn in functions + all_methods)
    risk_count = sum(len(fn.get("risk_points", [])) for fn in functions + all_methods)
    raise_count = sum(len(fn.get("raises", [])) for fn in functions + all_methods)
    return {
        "function_count": len(functions),
        "class_count": len(classes),
        "method_count": method_count,
        "boundary_condition_count": boundary_count,
        "risk_point_count": risk_count,
        "raise_path_count": raise_count,
    }


def _strip_private_keys(item: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in item.items() if not k.startswith("_")}


@mcp.tool()
def analyze_java_code(
    source_code: str | None = None,
    module_name: str = "TargetModule",
    compact: bool = True,
    include_docstrings: bool = False,
    include_decorators: bool = False,
    include_control_ir: bool = False,
    include_test_hints: bool = True,
    value: Any = None,
    tool: Any = None,
) -> dict[str, Any]:
    """
    Analyze Java code and return boundary-test-oriented JSON.

    Supports normal MCP arguments and n8n's default wrapper:
    {
      "value": {
        "source_code": "...",
        "module_name": "com.example.Calculator",
        "compact": true,
        "include_docstrings": false,
        "include_decorators": false,
        "include_control_ir": true,
        "include_test_hints": true
      },
      "tool": "Analysis_Server_analyze_java_code"
    }
    """
    _ = tool
    args = _extract_value_args(value)

    source_code = args.get("source_code", source_code)
    module_name = args.get("module_name", module_name)
    compact = args.get("compact", compact)
    include_docstrings = args.get("include_docstrings", include_docstrings)
    include_decorators = args.get("include_decorators", include_decorators)
    include_control_ir = args.get("include_control_ir", include_control_ir)
    include_test_hints = args.get("include_test_hints", include_test_hints)

    if not isinstance(source_code, str) or not source_code.strip():
        raise ValueError("source_code is required. Pass it directly or inside the top-level value object.")

    masked = _mask_java_source(source_code)
    package_name = _extract_package(source_code, masked)
    classes_raw = _extract_classes(
        source_code,
        masked,
        include_docstrings=include_docstrings,
        include_decorators=include_decorators,
    )
    methods_raw = _extract_methods(
        source_code,
        masked,
        classes_raw,
        include_docstrings=include_docstrings,
        include_decorators=include_decorators,
    )

    analyzed_methods = [
        _analyze_method(
            method,
            source_code,
            masked,
            include_control_ir=include_control_ir,
            include_test_hints=include_test_hints,
        )
        for method in methods_raw
    ]

    classes: list[dict[str, Any]] = []
    for cls in classes_raw:
        cls_item = _strip_private_keys(cls)
        cls_methods = [m for m in analyzed_methods if m.get("owner_class") == cls.get("name")]
        cls_item["methods"] = cls_methods
        classes.append(cls_item)

    primary_type = None
    public_types = [c.get("name") for c in classes_raw if c.get("visibility") == "public"]
    if public_types:
        primary_type = public_types[0]
    elif classes_raw:
        primary_type = classes_raw[0].get("name")

    result: dict[str, Any] = {
        "ir_version": "boundary-ir/java/1.0",
        "language": "java",
        "module_name": module_name,
        "package_name": package_name,
        "primary_type": primary_type,
        "summary": _build_summary([], classes),
        "functions": [],
        "classes": classes,
    }

    if not compact:
        result["global_notes"] = [
            "This IR is lightweight and test-oriented, not a full Java compiler AST.",
            "Expected outputs should be inferred by the agent from source semantics before writing JUnit tests.",
            "Length checks include array .length, String/Collection .length(), and .size() patterns where detectable.",
        ]

    return result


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
        port=int(os.getenv("PORT", "8003")),
    )
