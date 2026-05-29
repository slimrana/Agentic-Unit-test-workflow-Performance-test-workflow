import contextlib
import json
import os
import re
from dataclasses import dataclass
from typing import Any

import uvicorn
from mcp.server.fastmcp import FastMCP
from starlette.applications import Starlette
from starlette.routing import Mount

mcp = FastMCP(
    name="C++ Boundary Analysis MCP",
    instructions="Analyze C++ code structure for boundary-focused GoogleTest generation.",
    stateless_http=True,
    json_response=True,
    streamable_http_path="/",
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

CPP_KEYWORDS = {
    "alignas", "alignof", "and", "and_eq", "asm", "auto", "bitand", "bitor",
    "bool", "break", "case", "catch", "char", "char8_t", "char16_t", "char32_t",
    "class", "compl", "concept", "const", "consteval", "constexpr", "constinit",
    "const_cast", "continue", "co_await", "co_return", "co_yield", "decltype",
    "default", "delete", "do", "double", "dynamic_cast", "else", "enum", "explicit",
    "export", "extern", "false", "float", "for", "friend", "goto", "if", "inline",
    "int", "long", "mutable", "namespace", "new", "noexcept", "not", "not_eq",
    "nullptr", "operator", "or", "or_eq", "private", "protected", "public",
    "register", "reinterpret_cast", "requires", "return", "short", "signed",
    "sizeof", "static", "static_assert", "static_cast", "struct", "switch",
    "template", "this", "thread_local", "throw", "true", "try", "typedef",
    "typeid", "typename", "union", "unsigned", "using", "virtual", "void",
    "volatile", "wchar_t", "while", "xor", "xor_eq",
}

MISSING = object()


@dataclass
class FunctionSpan:
    name: str
    qualified_name: str
    owner_class: str | None
    return_type: str | None
    signature: str
    parameters: list[dict[str, Any]]
    lineno: int
    end_lineno: int
    body: str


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

    1. {"source_code": "..."}
    2. {"value": {"source_code": "..."}, "tool": "..."}
    3. {"value": "{\"source_code\":\"...\"}", "tool": "..."}
    4. [{"value": "{\"source_code\":\"...\"}", "tool": "..."}]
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


def _normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _strip_comments_preserve_lines(code: str) -> str:
    """
    Remove C/C++ comments while preserving line numbers and string literals.
    Comment characters are replaced by spaces, but newlines are preserved.
    """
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
    """
    Find the likely start position of a C++ function header before a body-opening brace.
    This is heuristic but avoids relying on a fragile module-level regex.
    """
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


def _split_top_level(text: str, delimiter: str = ",") -> list[str]:
    items: list[str] = []
    start = 0
    angle = 0
    paren = 0
    square = 0
    brace = 0
    state = "normal"
    quote = ""
    i = 0

    while i < len(text):
        ch = text[i]

        if state == "normal":
            if ch in {"'", '"'}:
                quote = ch
                state = "string"
            elif ch == "<":
                angle += 1
            elif ch == ">" and angle:
                angle -= 1
            elif ch == "(":
                paren += 1
            elif ch == ")" and paren:
                paren -= 1
            elif ch == "[":
                square += 1
            elif ch == "]" and square:
                square -= 1
            elif ch == "{":
                brace += 1
            elif ch == "}" and brace:
                brace -= 1
            elif (
                ch == delimiter
                and angle == 0
                and paren == 0
                and square == 0
                and brace == 0
            ):
                items.append(text[start:i].strip())
                start = i + 1

            i += 1
            continue

        if state == "string":
            if ch == "\\" and i + 1 < len(text):
                i += 2
                continue

            if ch == quote:
                state = "normal"

            i += 1
            continue

    tail = text[start:].strip()
    if tail:
        items.append(tail)

    return items


def _find_matching_left_paren(text: str, right_paren_pos: int) -> int | None:
    depth = 0
    i = right_paren_pos

    while i >= 0:
        ch = text[i]

        if ch == ")":
            depth += 1
        elif ch == "(":
            depth -= 1
            if depth == 0:
                return i

        i -= 1

    return None


def _remove_leading_templates(header: str) -> str:
    """
    Remove leading template<...> clauses from a function header.
    """
    s = header.strip()

    while s.startswith("template"):
        m = re.match(r"template\s*<", s)
        if not m:
            break

        start = s.find("<", m.start())
        if start < 0:
            break

        depth = 0
        end = None

        for i in range(start, len(s)):
            if s[i] == "<":
                depth += 1
            elif s[i] == ">":
                depth -= 1
                if depth == 0:
                    end = i
                    break

        if end is None:
            break

        s = s[end + 1:].strip()

    return s


def _split_default(param: str) -> tuple[str, str | None]:
    parts = _split_top_level(param, "=")

    if len(parts) <= 1:
        return param.strip(), None

    return parts[0].strip(), "=".join(parts[1:]).strip()


def _parse_parameter(param: str) -> dict[str, Any]:
    original = " ".join(param.strip().split())
    no_default, default = _split_default(original)

    if not no_default or no_default == "void":
        return {
            "name": None,
            "type": no_default or None,
            "default": default,
            "raw": original,
            "kind": "PARAMETER",
        }

    cleaned = re.sub(r"\[[^\]]*\]\s*$", "", no_default).strip()
    identifiers = re.findall(r"[A-Za-z_]\w*", cleaned)

    name = None
    for candidate in reversed(identifiers):
        if candidate not in CPP_KEYWORDS:
            name = candidate
            break

    if name:
        idx = cleaned.rfind(name)
        type_text = (cleaned[:idx] + cleaned[idx + len(name):]).strip()
        type_text = re.sub(r"\s+", " ", type_text).strip()
        if not type_text:
            type_text = None
    else:
        type_text = cleaned or None

    return {
        "name": name,
        "type": type_text,
        "default": default,
        "raw": original,
        "kind": "PARAMETER",
    }


def _parse_parameters(params_text: str) -> list[dict[str, Any]]:
    params_text = params_text.strip()

    if not params_text or params_text == "void":
        return []

    return [
        item
        for item in (_parse_parameter(p) for p in _split_top_level(params_text, ","))
        if item.get("name") or item.get("type")
    ]


def _extract_function_name(before_paren: str) -> tuple[str, str | None] | None:
    """
    Return (raw_function_name, prefix_before_name).
    Handles normal names, qualified names, destructors, and simple operator overload names.
    """
    before_paren = before_paren.strip()

    if not before_paren:
        return None

    op_match = re.search(r"(operator\s*[^\s]+)\s*$", before_paren)
    if op_match:
        name = op_match.group(1).strip()
        prefix = before_paren[:op_match.start()].strip() or None
        return name, prefix

    name_match = re.search(r"((?:[A-Za-z_]\w*::)*~?[A-Za-z_]\w*)\s*$", before_paren)
    if not name_match:
        return None

    name = name_match.group(1)
    prefix = before_paren[:name_match.start()].strip() or None
    return name, prefix


def _parse_function_header(header: str) -> dict[str, Any] | None:
    """
    Heuristically parse a C++ function header without compiling a complex regex.
    """
    header = _remove_leading_templates(header.strip())

    if not header:
        return None

    if re.match(r"^(class|struct|namespace|enum|union)\b", header):
        return None

    if "(" not in header or ")" not in header:
        return None

    right_paren = header.rfind(")")
    left_paren = _find_matching_left_paren(header, right_paren)

    if left_paren is None:
        return None

    before_paren = header[:left_paren].strip()
    params_text = header[left_paren + 1:right_paren]
    suffix = header[right_paren + 1:].strip()

    if before_paren.startswith(("if ", "for ", "while ", "switch ", "catch ")):
        return None

    name_info = _extract_function_name(before_paren)
    if not name_info:
        return None

    raw_name, prefix = name_info
    simple_name = raw_name.split("::")[-1].strip()

    if simple_name in CONTROL_KEYWORDS:
        return None

    if simple_name in {"class", "struct", "namespace", "enum", "union"}:
        return None

    params = _parse_parameters(params_text)
    owner_class = raw_name.rsplit("::", 1)[0] if "::" in raw_name else None

    signature = _normalize_space(header)

    if suffix:
        signature = _normalize_space(f"{before_paren}({params_text}) {suffix}")

    return {
        "name": simple_name,
        "qualified_name": raw_name,
        "owner_class": owner_class,
        "return_type": prefix,
        "signature": signature,
        "parameters": params,
    }


def _find_cpp_functions(source_code: str) -> list[FunctionSpan]:
    clean = _strip_comments_preserve_lines(source_code)
    functions: list[FunctionSpan] = []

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
        body = source_code[open_pos + 1:close_pos]

        functions.append(
            FunctionSpan(
                name=parsed["name"],
                qualified_name=parsed["qualified_name"],
                owner_class=parsed["owner_class"],
                return_type=parsed["return_type"],
                signature=parsed["signature"],
                parameters=parsed["parameters"],
                lineno=lineno,
                end_lineno=end_lineno,
                body=body,
            )
        )

    seen = set()
    out: list[FunctionSpan] = []

    for fn in functions:
        key = (fn.qualified_name, fn.lineno, fn.end_lineno, fn.signature)
        if key not in seen:
            seen.add(key)
            out.append(fn)

    return out


def _param_names(fn: FunctionSpan) -> set[str]:
    return {
        str(p["name"])
        for p in fn.parameters
        if p.get("name")
    }


def _param_refs(expr: str, params: set[str]) -> list[str]:
    return sorted(
        name
        for name in params
        if re.search(rf"\b{re.escape(name)}\b", expr)
    )


def _literal_from_text(text: str) -> Any:
    s = text.strip()

    if re.fullmatch(r"-?\d+", s):
        try:
            return int(s)
        except Exception:
            return MISSING

    if re.fullmatch(r"-?(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?", s):
        try:
            return float(s)
        except Exception:
            return MISSING

    if s in {"true", "false"}:
        return s == "true"

    if s in {"nullptr", "NULL"}:
        return None

    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        return s[1:-1]

    return MISSING


def _numeric_focus_values(value: int | float) -> list[Any]:
    if isinstance(value, bool):
        return [False, True]

    if isinstance(value, int):
        return [value - 1, value, value + 1]

    if isinstance(value, float):
        return [value - 0.1, value, value + 0.1]

    return [value]


def _invert_operator(op: str) -> str:
    mapping = {
        "<": ">",
        "<=": ">=",
        ">": "<",
        ">=": "<=",
        "==": "==",
        "!=": "!=",
    }
    return mapping.get(op, op)


def _dedupe(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen = set()
    out: list[dict[str, Any]] = []

    for item in items:
        key = json.dumps(item, sort_keys=True, ensure_ascii=False, default=str)
        if key not in seen:
            seen.add(key)
            out.append(item)

    return out


def _condition_texts(body: str, base_lineno: int) -> list[tuple[str, str, int]]:
    items: list[tuple[str, str, int]] = []

    pattern = re.compile(
        r"\b(if|while|for)\s*\(([^;\n{}]*(?:;[^;\n{}]*){0,2})\)",
        re.S,
    )

    for match in pattern.finditer(body):
        kind = match.group(1)
        expr = _normalize_space(match.group(2))
        lineno = base_lineno + body.count("\n", 0, match.start())
        items.append((kind, expr, lineno))

    for match in re.finditer(r"\bassert\s*\(([\s\S]*?)\)\s*;", body):
        expr = _normalize_space(match.group(1))
        lineno = base_lineno + body.count("\n", 0, match.start())
        items.append(("assert", expr, lineno))

    return items


def _collect_compare_boundaries(expr: str, params: set[str], lineno: int) -> list[dict[str, Any]]:
    boundaries: list[dict[str, Any]] = []

    if not params:
        return boundaries

    param_alt = "|".join(re.escape(p) for p in sorted(params, key=len, reverse=True))
    literal = r"(?:-?\d+(?:\.\d+)?|true|false|nullptr|NULL|\"[^\"]*\"|'[^']*')"
    accessor = r"(?:\s*(?:\.|->)\s*(?:size|length|empty)\s*\(\s*\))?"

    left_param = rf"\b(?P<param>{param_alt})\b(?P<accessor>{accessor})"
    op = r"(?P<op>==|!=|<=|>=|<|>)"

    for match in re.finditer(rf"{left_param}\s*{op}\s*(?P<lit>{literal})", expr):
        param = match.group("param")
        access = _normalize_space(match.group("accessor") or "")
        oper = match.group("op")
        lit_text = match.group("lit")
        lit = _literal_from_text(lit_text)

        if access and any(name in access for name in ("size", "length")) and isinstance(lit, int):
            boundaries.append(
                {
                    "kind": "length_threshold",
                    "parameter": param,
                    "operator": oper,
                    "threshold": lit,
                    "focus_lengths": [max(0, lit - 1), lit, lit + 1],
                    "lineno": lineno,
                    "expr": expr,
                }
            )
        elif "empty" in access:
            boundaries.append(
                {
                    "kind": "emptiness_check",
                    "parameter": param,
                    "operator": oper,
                    "focus_empty": True,
                    "focus_non_empty": True,
                    "lineno": lineno,
                    "expr": expr,
                }
            )
        elif isinstance(lit, (int, float)) and not isinstance(lit, bool):
            boundaries.append(
                {
                    "kind": "numeric_threshold",
                    "parameter": param,
                    "operator": oper,
                    "threshold": lit,
                    "focus_values": _numeric_focus_values(lit),
                    "lineno": lineno,
                    "expr": expr,
                }
            )
        elif lit is None:
            boundaries.append(
                {
                    "kind": "null_check",
                    "parameter": param,
                    "operator": oper,
                    "focus_values": ["nullptr", "non_null_sample"],
                    "lineno": lineno,
                    "expr": expr,
                }
            )
        elif lit is not MISSING:
            boundaries.append(
                {
                    "kind": "literal_comparison",
                    "parameter": param,
                    "operator": oper,
                    "literal": lit,
                    "focus_values": [lit],
                    "lineno": lineno,
                    "expr": expr,
                }
            )

    right_param = rf"(?P<lit>{literal})\s*{op}\s*{left_param}"

    for match in re.finditer(right_param, expr):
        param = match.group("param")
        access = _normalize_space(match.group("accessor") or "")
        oper = _invert_operator(match.group("op"))
        lit = _literal_from_text(match.group("lit"))

        if access and any(name in access for name in ("size", "length")) and isinstance(lit, int):
            boundaries.append(
                {
                    "kind": "length_threshold",
                    "parameter": param,
                    "operator": oper,
                    "threshold": lit,
                    "focus_lengths": [max(0, lit - 1), lit, lit + 1],
                    "lineno": lineno,
                    "expr": expr,
                }
            )
        elif isinstance(lit, (int, float)) and not isinstance(lit, bool):
            boundaries.append(
                {
                    "kind": "numeric_threshold",
                    "parameter": param,
                    "operator": oper,
                    "threshold": lit,
                    "focus_values": _numeric_focus_values(lit),
                    "lineno": lineno,
                    "expr": expr,
                }
            )
        elif lit is None:
            boundaries.append(
                {
                    "kind": "null_check",
                    "parameter": param,
                    "operator": oper,
                    "focus_values": ["nullptr", "non_null_sample"],
                    "lineno": lineno,
                    "expr": expr,
                }
            )

    for param in params:
        if re.fullmatch(rf"\s*!?\s*{re.escape(param)}\s*", expr):
            boundaries.append(
                {
                    "kind": "truthiness",
                    "parameter": param,
                    "focus_false_values": [False, 0, "nullptr"],
                    "focus_true_values": [True, 1, "non_null_sample"],
                    "lineno": lineno,
                    "expr": expr,
                }
            )

        if re.search(rf"\b{re.escape(param)}\s*(?:\.|->)\s*empty\s*\(\s*\)", expr):
            boundaries.append(
                {
                    "kind": "emptiness_check",
                    "parameter": param,
                    "focus_empty": True,
                    "focus_non_empty": True,
                    "lineno": lineno,
                    "expr": expr,
                }
            )

    return boundaries


def _collect_boundaries(fn: FunctionSpan, params: set[str]) -> list[dict[str, Any]]:
    boundaries: list[dict[str, Any]] = []

    for kind, expr, lineno in _condition_texts(fn.body, fn.lineno):
        for item in _collect_compare_boundaries(expr, params, lineno):
            item["control"] = kind
            boundaries.append(item)

    return _dedupe(boundaries)


def _collect_control_ir(fn: FunctionSpan, params: set[str]) -> list[dict[str, Any]]:
    ir: list[dict[str, Any]] = []

    for kind, expr, lineno in _condition_texts(fn.body, fn.lineno):
        ir.append(
            {
                "type": "branch" if kind in {"if", "while", "for"} else "assert",
                "control": kind,
                "lineno": lineno,
                "expr": expr,
                "parameters": _param_refs(expr, params),
            }
        )

    for match in re.finditer(r"\bthrow\b\s*([^;]*);", fn.body):
        expr = _normalize_space(match.group(1))
        lineno = fn.lineno + fn.body.count("\n", 0, match.start())
        ir.append(
            {
                "type": "throw",
                "lineno": lineno,
                "expr": expr,
            }
        )

    return _dedupe(ir)


def _collect_risk_points(fn: FunctionSpan, params: set[str]) -> list[dict[str, Any]]:
    risks: list[dict[str, Any]] = []
    body_lines = fn.body.splitlines()

    for offset, line in enumerate(body_lines, start=1):
        lineno = fn.lineno + offset - 1
        stripped = _normalize_space(line)

        if not stripped:
            continue

        for param in params:
            p = re.escape(param)

            if re.search(rf"[/%]\s*\(*\s*\b{p}\b", stripped):
                risks.append(
                    {
                        "kind": "zero_division_risk",
                        "parameters": [param],
                        "lineno": lineno,
                        "expr": stripped,
                        "note": "right operand participates in division/modulo; cover zero-like values",
                    }
                )

            if re.search(rf"\b{p}\s*\[", stripped) or re.search(rf"\b{p}\s*(?:\.|->)\s*at\s*\(", stripped):
                risks.append(
                    {
                        "kind": "index_access_risk",
                        "parameters": [param],
                        "lineno": lineno,
                        "expr": stripped,
                        "note": "index access may fail on empty / short containers",
                    }
                )

            if re.search(rf"\b{p}\s*(?:\.|->)\s*(front|back|pop_back|pop_front)\s*\(", stripped):
                risks.append(
                    {
                        "kind": "empty_container_risk",
                        "parameters": [param],
                        "lineno": lineno,
                        "expr": stripped,
                        "note": "container operation is unsafe on empty containers",
                    }
                )

            if re.search(rf"\*\s*\b{p}\b", stripped) or re.search(rf"\b{p}\s*->", stripped):
                risks.append(
                    {
                        "kind": "null_dereference_risk",
                        "parameters": [param],
                        "lineno": lineno,
                        "expr": stripped,
                        "note": "pointer dereference should cover nullptr and valid pointer cases",
                    }
                )

    return _dedupe(risks)


def _collect_raises(fn: FunctionSpan) -> list[dict[str, Any]]:
    raises: list[dict[str, Any]] = []

    for match in re.finditer(r"\bthrow\b\s*([^;]*);", fn.body):
        expr = _normalize_space(match.group(1))
        lineno = fn.lineno + fn.body.count("\n", 0, match.start())
        exc_match = re.match(r"([A-Za-z_]\w*(?:::[A-Za-z_]\w*)*)", expr)

        raises.append(
            {
                "exception": exc_match.group(1) if exc_match else None,
                "lineno": lineno,
                "expr": expr,
            }
        )

    return _dedupe(raises)


def _build_test_hints(
    boundaries: list[dict[str, Any]],
    risks: list[dict[str, Any]],
    raises: list[dict[str, Any]],
) -> list[str]:
    hints: list[str] = []

    for item in boundaries:
        kind = item["kind"]

        if kind == "numeric_threshold":
            hints.append(
                f"Cover {item['parameter']} around threshold {item['threshold']} (before / equal / after)."
            )
        elif kind == "length_threshold":
            hints.append(
                f"Cover lengths of {item['parameter']} around {item['threshold']} (n-1 / n / n+1)."
            )
        elif kind == "null_check":
            hints.append(f"Cover {item['parameter']} for nullptr and non-null values.")
        elif kind == "truthiness":
            hints.append(f"Cover truthy and falsy values for {item['parameter']}.")
        elif kind == "literal_comparison":
            hints.append(f"Cover matching and non-matching literals for {item['parameter']}.")
        elif kind == "emptiness_check":
            hints.append(f"Cover empty and non-empty values for {item['parameter']}.")

    for item in risks:
        if item["kind"] == "zero_division_risk":
            hints.append("Cover divisor equal to zero and near-zero cases.")
        elif item["kind"] == "index_access_risk":
            hints.append("Cover empty and short sequence index access.")
        elif item["kind"] == "empty_container_risk":
            hints.append("Cover empty container before front/back/pop/at operations.")
        elif item["kind"] == "null_dereference_risk":
            hints.append("Cover nullptr and valid pointer dereference paths.")

    for item in raises:
        if item.get("exception"):
            hints.append(f"Assert thrown exception path for {item['exception']}.")

    return sorted(set(hints))


def _analyze_function(
    fn: FunctionSpan,
    *,
    include_control_ir: bool,
    include_test_hints: bool,
) -> dict[str, Any]:
    params = _param_names(fn)
    boundaries = _collect_boundaries(fn, params)
    risks = _collect_risk_points(fn, params)
    raises = _collect_raises(fn)

    result: dict[str, Any] = {
        "name": fn.name,
        "qualified_name": fn.qualified_name,
        "owner_class": fn.owner_class,
        "return_type": fn.return_type,
        "signature": fn.signature,
        "parameters": fn.parameters,
        "boundary_conditions": boundaries,
        "risk_points": risks,
        "raises": raises,
        "lineno": fn.lineno,
        "end_lineno": fn.end_lineno,
    }

    if include_control_ir:
        result["control_ir"] = _collect_control_ir(fn, params)

    if include_test_hints:
        result["test_hints"] = _build_test_hints(boundaries, risks, raises)

    return result


def _build_summary(
    functions: list[dict[str, Any]],
    classes: list[dict[str, Any]],
) -> dict[str, Any]:
    method_count = sum(len(cls.get("methods", [])) for cls in classes)

    all_functions = [
        *functions,
        *[
            method
            for cls in classes
            for method in cls.get("methods", [])
        ],
    ]

    boundary_count = sum(len(fn.get("boundary_conditions", [])) for fn in all_functions)
    risk_count = sum(len(fn.get("risk_points", [])) for fn in all_functions)
    raise_count = sum(len(fn.get("raises", [])) for fn in all_functions)

    return {
        "function_count": len(functions),
        "class_count": len(classes),
        "method_count": method_count,
        "boundary_condition_count": boundary_count,
        "risk_point_count": risk_count,
        "throw_path_count": raise_count,
    }


def _group_functions(
    function_items: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    free_functions: list[dict[str, Any]] = []
    class_map: dict[str, dict[str, Any]] = {}

    for item in function_items:
        owner = item.get("owner_class")

        if owner:
            cls = class_map.setdefault(
                owner,
                {
                    "name": owner,
                    "methods": [],
                },
            )
            cls["methods"].append(item)
        else:
            free_functions.append(item)

    return free_functions, list(class_map.values())


@mcp.tool()
def analyze_cpp_code(
    source_code: str | None = None,
    module_name: str = "target",
    source_file_name: str = "target.cpp",
    compact: bool = True,
    include_control_ir: bool = False,
    include_test_hints: bool = True,
    value: Any = None,
    tool: str | None = None,
) -> dict[str, Any]:
    """
    Analyze C++ source code and return boundary-test-oriented JSON.

    Supports normal MCP arguments:

    {
      "source_code": "...",
      "module_name": "target"
    }

    and n8n's default wrapper:

    {
      "value": {
        "source_code": "...",
        "module_name": "target",
        "compact": true,
        "include_control_ir": true,
        "include_test_hints": true
      },
      "tool": "Analysis_Server_analyze_cpp_code"
    }
    """
    _ = tool
    args = _extract_value_args(value)

    source_code = args.get("source_code", source_code)
    module_name = args.get("module_name", module_name)
    source_file_name = args.get("source_file_name", source_file_name)
    compact = bool(args.get("compact", compact))
    include_control_ir = bool(args.get("include_control_ir", include_control_ir))
    include_test_hints = bool(args.get("include_test_hints", include_test_hints))

    if not isinstance(source_code, str) or not source_code.strip():
        raise ValueError("source_code is required. Pass it directly or inside the top-level value object.")

    spans = _find_cpp_functions(source_code)

    analyzed = [
        _analyze_function(
            fn,
            include_control_ir=include_control_ir,
            include_test_hints=include_test_hints,
        )
        for fn in spans
    ]

    functions, classes = _group_functions(analyzed)

    result: dict[str, Any] = {
        "ir_version": "boundary-ir-cpp/1.0",
        "language": "cpp",
        "module_name": module_name,
        "source_file_name": source_file_name,
        "summary": _build_summary(functions, classes),
        "functions": functions,
        "classes": classes,
    }

    if not compact:
        result["global_notes"] = [
            "This IR is lightweight and test-oriented, not a full C++ compiler AST.",
            "Expected outputs should be inferred by the agent from C++ source semantics before writing GoogleTest cases.",
            "Generated tests should target boundary values from boundary_conditions and risk_points.",
        ]

    return result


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
        port=int(os.getenv("PORT", "8005")),
    )
