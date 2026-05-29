import ast
import contextlib
import json
import os
from typing import Any

import uvicorn
from mcp.server.fastmcp import FastMCP
from starlette.applications import Starlette
from starlette.routing import Mount

mcp = FastMCP(
    name="Boundary Analysis MCP",
    instructions="Analyze Python code structure for boundary-focused unit testing.",
    stateless_http=True,
    json_response=True,
    streamable_http_path="/",
)

MISSING = object()


def _extract_value_args(value: dict[str, Any] | None) -> dict[str, Any]:
    """
    Extract real tool arguments from n8n's default shape:

    {
      "value": {
        "source_code": "...",
        "module_name": "target_module",
        ...
      },
      "tool": "Analysis_Server_analyze_python_code"
    }

    If `value` is already the inner argument dict, return it unchanged.
    """
    if not isinstance(value, dict):
        return {}
    inner = value.get("value")
    if isinstance(inner, dict):
        return inner
    return value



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


def _dedupe(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen = set()
    out = []
    for item in items:
        key = json.dumps(item, sort_keys=True, ensure_ascii=False, default=str)
        if key not in seen:
            seen.add(key)
            out.append(item)
    return out


def _collect_parameters(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> list[dict[str, Any]]:
    params: list[dict[str, Any]] = []

    posonly = list(getattr(fn.args, "posonlyargs", []))
    regular = [("POSITIONAL_ONLY", a) for a in posonly] + [
        ("POSITIONAL_OR_KEYWORD", a) for a in fn.args.args
    ]
    regular_defaults = [None] * (len(regular) - len(fn.args.defaults)) + list(fn.args.defaults)

    for (kind, arg), default in zip(regular, regular_defaults):
        params.append(
            {
                "name": arg.arg,
                "kind": kind,
                "annotation": _safe_unparse(arg.annotation),
                "default": _safe_unparse(default),
            }
        )

    if fn.args.vararg:
        params.append(
            {
                "name": fn.args.vararg.arg,
                "kind": "VAR_POSITIONAL",
                "annotation": _safe_unparse(fn.args.vararg.annotation),
                "default": None,
            }
        )

    for arg, default in zip(fn.args.kwonlyargs, fn.args.kw_defaults):
        params.append(
            {
                "name": arg.arg,
                "kind": "KEYWORD_ONLY",
                "annotation": _safe_unparse(arg.annotation),
                "default": _safe_unparse(default),
            }
        )

    if fn.args.kwarg:
        params.append(
            {
                "name": fn.args.kwarg.arg,
                "kind": "VAR_KEYWORD",
                "annotation": _safe_unparse(fn.args.kwarg.annotation),
                "default": None,
            }
        )

    return params


def _param_names(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    return {p["name"] for p in _collect_parameters(fn)}


def _param_refs(node: ast.AST, params: set[str]) -> list[str]:
    refs = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and sub.id in params:
            refs.add(sub.id)
    return sorted(refs)


def _invert_operator(op: ast.cmpop) -> ast.cmpop:
    mapping = {
        ast.Lt: ast.Gt,
        ast.LtE: ast.GtE,
        ast.Gt: ast.Lt,
        ast.GtE: ast.LtE,
        ast.Eq: ast.Eq,
        ast.NotEq: ast.NotEq,
        ast.Is: ast.Is,
        ast.IsNot: ast.IsNot,
        ast.In: ast.In,
        ast.NotIn: ast.NotIn,
    }
    return mapping.get(type(op), type(op))()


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


def _numeric_focus_values(value: int | float) -> list[Any]:
    if isinstance(value, bool):
        return [False, True]
    if isinstance(value, int):
        return [value - 1, value, value + 1]
    if isinstance(value, float):
        return [value - 0.1, value, value + 0.1]
    return [value]


def _build_compare_boundary(
    left: ast.AST,
    op: ast.cmpop,
    right: ast.AST,
    params: set[str],
    lineno: int | None,
) -> dict[str, Any] | None:
    left_lit = _literal(left)
    right_lit = _literal(right)

    if left_lit is not MISSING and right_lit is MISSING:
        left, right = right, left
        op = _invert_operator(op)
        left_lit, right_lit = right_lit, left_lit

    expr = f"{_safe_unparse(left)} {type(op).__name__} {_safe_unparse(right)}"

    if isinstance(left, ast.Name) and left.id in params and right_lit is not MISSING:
        value = right_lit
        if isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq)):
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return {
                    "kind": "numeric_threshold",
                    "parameter": left.id,
                    "operator": type(op).__name__,
                    "threshold": value,
                    "focus_values": _numeric_focus_values(value),
                    "lineno": lineno,
                    "expr": expr,
                }
            if value is None or isinstance(value, (str, bool)):
                return {
                    "kind": "literal_comparison",
                    "parameter": left.id,
                    "operator": type(op).__name__,
                    "literal": value,
                    "focus_values": [value],
                    "lineno": lineno,
                    "expr": expr,
                }
        if isinstance(op, (ast.Is, ast.IsNot)) and value is None:
            return {
                "kind": "none_check",
                "parameter": left.id,
                "operator": type(op).__name__,
                "focus_values": [None, "NON_NONE_SAMPLE"],
                "lineno": lineno,
                "expr": expr,
            }

    is_len, len_param = _is_len_call(left, params)
    if is_len and len_param and isinstance(right_lit, int):
        return {
            "kind": "length_threshold",
            "parameter": len_param,
            "operator": type(op).__name__,
            "threshold": right_lit,
            "focus_lengths": [max(0, right_lit - 1), right_lit, right_lit + 1],
            "lineno": lineno,
            "expr": expr,
        }

    return None


def _truthiness_boundary(test: ast.AST, params: set[str], lineno: int | None) -> dict[str, Any] | None:
    if isinstance(test, ast.Name) and test.id in params:
        return {
            "kind": "truthiness",
            "parameter": test.id,
            "focus_false_values": [None, 0, "", [], False],
            "focus_true_values": [1, "x", [1], True],
            "lineno": lineno,
            "expr": _safe_unparse(test),
        }
    if (
        isinstance(test, ast.UnaryOp)
        and isinstance(test.op, ast.Not)
        and isinstance(test.operand, ast.Name)
        and test.operand.id in params
    ):
        return {
            "kind": "truthiness",
            "parameter": test.operand.id,
            "focus_false_values": [None, 0, "", [], False],
            "focus_true_values": [1, "x", [1], True],
            "lineno": lineno,
            "expr": _safe_unparse(test),
        }
    return None


def _collect_control_ir(fn: ast.FunctionDef | ast.AsyncFunctionDef, params: set[str]) -> list[dict[str, Any]]:
    ir = []
    for node in ast.walk(fn):
        if isinstance(node, (ast.If, ast.While, ast.Assert)):
            test = node.test
            ir.append(
                {
                    "type": "branch",
                    "lineno": getattr(node, "lineno", None),
                    "expr": _safe_unparse(test),
                    "parameters": _param_refs(test, params),
                }
            )
        elif isinstance(node, ast.Raise):
            exc_name = None
            if node.exc is not None:
                exc_name = _safe_unparse(node.exc.func) if isinstance(node.exc, ast.Call) else _safe_unparse(node.exc)
            ir.append(
                {
                    "type": "raise",
                    "lineno": getattr(node, "lineno", None),
                    "exception": exc_name,
                    "expr": _safe_unparse(node.exc),
                }
            )
    return _dedupe(ir)


def _collect_boundaries(fn: ast.FunctionDef | ast.AsyncFunctionDef, params: set[str]) -> list[dict[str, Any]]:
    boundaries = []
    for node in ast.walk(fn):
        if isinstance(node, ast.Compare):
            chain_lefts = [node.left] + list(node.comparators[:-1])
            chain_rights = list(node.comparators)
            for left, op, right in zip(chain_lefts, node.ops, chain_rights):
                item = _build_compare_boundary(left, op, right, params, getattr(node, "lineno", None))
                if item:
                    boundaries.append(item)
        if isinstance(node, (ast.If, ast.While)):
            item = _truthiness_boundary(node.test, params, getattr(node, "lineno", None))
            if item:
                boundaries.append(item)
    return _dedupe(boundaries)


def _collect_risk_points(fn: ast.FunctionDef | ast.AsyncFunctionDef, params: set[str]) -> list[dict[str, Any]]:
    risks = []
    for node in ast.walk(fn):
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)):
            refs = _param_refs(node.right, params)
            if refs:
                risks.append(
                    {
                        "kind": "zero_division_risk",
                        "parameters": refs,
                        "lineno": getattr(node, "lineno", None),
                        "expr": _safe_unparse(node),
                        "note": "right operand participates in division/modulo; cover zero-like values",
                    }
                )

        if isinstance(node, ast.Subscript):
            refs = _param_refs(node.value, params)
            if refs:
                risks.append(
                    {
                        "kind": "index_access_risk",
                        "parameters": refs,
                        "lineno": getattr(node, "lineno", None),
                        "expr": _safe_unparse(node),
                        "note": "subscript access may fail on empty / short sequences",
                    }
                )

        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in {"min", "max", "next"}
            and node.args
        ):
            refs = _param_refs(node.args[0], params)
            if refs:
                risks.append(
                    {
                        "kind": "empty_iterable_risk",
                        "parameters": refs,
                        "lineno": getattr(node, "lineno", None),
                        "expr": _safe_unparse(node),
                        "note": f"{node.func.id}(...) may fail on empty iterables",
                    }
                )
    return _dedupe(risks)


def _collect_raises(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> list[dict[str, Any]]:
    raises = []
    for node in ast.walk(fn):
        if isinstance(node, ast.Raise):
            exc_name = None
            if node.exc is not None:
                exc_name = _safe_unparse(node.exc.func) if isinstance(node.exc, ast.Call) else _safe_unparse(node.exc)
            raises.append(
                {
                    "exception": exc_name,
                    "lineno": getattr(node, "lineno", None),
                    "expr": _safe_unparse(node.exc),
                }
            )
    return _dedupe(raises)


def _build_test_hints(
    boundaries: list[dict[str, Any]],
    risks: list[dict[str, Any]],
    raises: list[dict[str, Any]],
) -> list[str]:
    hints = []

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
        elif kind == "none_check":
            hints.append(f"Cover {item['parameter']} for None and non-None.")
        elif kind == "truthiness":
            hints.append(f"Cover truthy and falsy values for {item['parameter']}.")
        elif kind == "literal_comparison":
            hints.append(f"Cover matching and non-matching literals for {item['parameter']}.")

    for item in risks:
        if item["kind"] == "zero_division_risk":
            hints.append("Cover divisor equal to zero and near-zero cases.")
        elif item["kind"] == "index_access_risk":
            hints.append("Cover empty and short sequence access.")
        elif item["kind"] == "empty_iterable_risk":
            hints.append("Cover empty iterable for min/max/next style operations.")

    for item in raises:
        if item["exception"]:
            hints.append(f"Assert raised exception path for {item['exception']}.")

    return sorted(set(hints))


def _analyze_function(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    class_name: str | None = None,
    *,
    include_docstrings: bool,
    include_decorators: bool,
    include_control_ir: bool,
    include_test_hints: bool,
) -> dict[str, Any]:
    params = _param_names(fn)
    boundaries = _collect_boundaries(fn, params)
    risks = _collect_risk_points(fn, params)
    raises = _collect_raises(fn)

    result: dict[str, Any] = {
        "name": fn.name,
        "qualified_name": f"{class_name}.{fn.name}" if class_name else fn.name,
        "owner_class": class_name,
        "is_async": isinstance(fn, ast.AsyncFunctionDef),
        "parameters": _collect_parameters(fn),
        "returns": _safe_unparse(fn.returns),
        "boundary_conditions": boundaries,
        "risk_points": risks,
        "raises": raises,
        "lineno": getattr(fn, "lineno", None),
    }

    if include_decorators:
        result["decorators"] = [_safe_unparse(d) for d in fn.decorator_list]

    if include_docstrings:
        result["docstring"] = ast.get_docstring(fn)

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
    boundary_count = sum(len(fn.get("boundary_conditions", [])) for fn in functions)
    boundary_count += sum(
        len(method.get("boundary_conditions", []))
        for cls in classes
        for method in cls.get("methods", [])
    )

    risk_count = sum(len(fn.get("risk_points", [])) for fn in functions)
    risk_count += sum(
        len(method.get("risk_points", []))
        for cls in classes
        for method in cls.get("methods", [])
    )

    raise_count = sum(len(fn.get("raises", [])) for fn in functions)
    raise_count += sum(
        len(method.get("raises", []))
        for cls in classes
        for method in cls.get("methods", [])
    )

    return {
        "function_count": len(functions),
        "class_count": len(classes),
        "method_count": method_count,
        "boundary_condition_count": boundary_count,
        "risk_point_count": risk_count,
        "raise_path_count": raise_count,
    }


@mcp.tool()
def analyze_python_code(
    source_code: str | None = None,
    module_name: str = "target_module",
    compact: bool = True,
    include_docstrings: bool = False,
    include_decorators: bool = False,
    include_control_ir: bool = False,
    include_test_hints: bool = True,
    value: dict[str, Any] | None = None,
    tool: str | None = None,
) -> dict[str, Any]:
    """
    Analyze Python code and return boundary-test-oriented JSON.

    Supports both normal MCP arguments:

    {
      "source_code": "...",
      "module_name": "target_module"
    }

    and n8n's default wrapper:

    {
      "value": {
        "source_code": "...",
        "module_name": "target_module",
        "compact": true,
        "include_docstrings": false,
        "include_decorators": false,
        "include_control_ir": true,
        "include_test_hints": true
      },
      "tool": "Analysis_Server_analyze_python_code"
    }

    compact=True:
      - returns a slimmer IR
      - omits verbose notes
      - keeps only analysis data needed by downstream test generation
    """
    _ = tool  # Accept and ignore n8n's top-level tool name.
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

    tree = ast.parse(source_code)
    functions: list[dict[str, Any]] = []
    classes: list[dict[str, Any]] = []

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            functions.append(
                _analyze_function(
                    node,
                    include_docstrings=include_docstrings,
                    include_decorators=include_decorators,
                    include_control_ir=include_control_ir,
                    include_test_hints=include_test_hints,
                )
            )
        elif isinstance(node, ast.ClassDef):
            methods = []
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    methods.append(
                        _analyze_function(
                            item,
                            class_name=node.name,
                            include_docstrings=include_docstrings,
                            include_decorators=include_decorators,
                            include_control_ir=include_control_ir,
                            include_test_hints=include_test_hints,
                        )
                    )

            class_item: dict[str, Any] = {
                "name": node.name,
                "lineno": getattr(node, "lineno", None),
                "methods": methods,
            }

            if include_docstrings:
                class_item["docstring"] = ast.get_docstring(node)

            if include_decorators:
                class_item["decorators"] = [_safe_unparse(d) for d in node.decorator_list]

            classes.append(class_item)

    result: dict[str, Any] = {
        "ir_version": "boundary-ir/1.1",
        "module_name": module_name,
        "summary": _build_summary(functions, classes),
        "functions": functions,
        "classes": classes,
    }

    if not compact:
        result["global_notes"] = [
            "This IR is lightweight and test-oriented, not compiler SSA/bytecode IR.",
            "Expected outputs should be inferred by the agent from source semantics before writing pytest.",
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
        port=int(os.getenv("PORT", "8001")),
    )
