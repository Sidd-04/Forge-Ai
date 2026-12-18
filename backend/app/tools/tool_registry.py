from __future__ import annotations

import ast
import csv
import datetime as dt
import operator
from pathlib import Path
from typing import Any, Callable, Optional

import httpx

from backend.app.models.schemas import ToolSpec

_SAFE_OPS: dict[type, Callable[..., Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _safe_eval_expr(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _safe_eval_expr(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
        left = _safe_eval_expr(node.left)
        right = _safe_eval_expr(node.right)
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise ZeroDivisionError("Division by zero")
        return float(_SAFE_OPS[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
        return float(_SAFE_OPS[type(node.op)](_safe_eval_expr(node.operand)))
    raise ValueError("Unsupported mathematical expression")


def execute_calculator(args: dict[str, Any], context: dict[str, Any] | None = None) -> dict[str, Any]:
    expr = str(args.get("expression", "")).strip()
    if not expr:
        return {"ok": False, "error": "Missing 'expression' parameter."}
    try:
        tree = ast.parse(expr, mode="eval")
        result = _safe_eval_expr(tree)
        if result.is_integer():
            result_val: int | float = int(result)
        else:
            result_val = round(result, 6)
        return {"ok": True, "expression": expr, "result": result_val}
    except Exception as exc:
        return {"ok": False, "error": f"Calculation failed: {exc}"}


def execute_current_date(args: dict[str, Any], context: dict[str, Any] | None = None) -> dict[str, Any]:
    now = dt.datetime.now(dt.timezone.utc)
    return {
        "ok": True,
        "iso_utc": now.isoformat(),
        "date": now.strftime("%Y-%m-%d"),
        "day_of_week": now.strftime("%A"),
        "year": now.year,
    }


def execute_csv_lookup(args: dict[str, Any], context: dict[str, Any] | None = None) -> dict[str, Any]:
    query = str(args.get("query", "")).strip().lower()
    column = str(args.get("column", "")).strip()
    limit = int(args.get("limit", 10))
    if not query:
        return {"ok": False, "error": "Missing 'query' parameter."}

    csv_paths: list[Path] = []
    if context and "document_paths" in context:
        for p in context["document_paths"]:
            path = Path(p)
            if path.suffix.lower() == ".csv" and path.exists():
                csv_paths.append(path)

    if not csv_paths:
        return {"ok": False, "error": "No CSV files available in this agent's knowledge base."}

    matches: list[dict[str, Any]] = []
    tokens = [t for t in query.split() if len(t) >= 2]
    for path in csv_paths:
        with open(path, "r", encoding="utf-8-sig", errors="replace", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if column and column in row:
                    haystack = str(row[column]).lower()
                else:
                    haystack = " ".join(str(v) for v in row.values() if v is not None).lower()
                if query in haystack or (tokens and all(t in haystack for t in tokens)):
                    matches.append({"source": path.name, "row": dict(row)})
                    if len(matches) >= limit:
                        break
        if len(matches) >= limit:
            break

    return {
        "ok": True,
        "query": query,
        "match_count": len(matches),
        "matches": matches,
    }


def execute_public_http_api(args: dict[str, Any], context: dict[str, Any] | None = None) -> dict[str, Any]:
    latitude = args.get("latitude")
    longitude = args.get("longitude")
    endpoint = str(args.get("endpoint", "")).strip()

    if endpoint:
        if not endpoint.startswith("https://api.open-meteo.com/"):
            return {"ok": False, "error": "Only keyless Open-Meteo API endpoints are permitted."}
        url = endpoint
    elif latitude is not None and longitude is not None:
        url = (
            f"https://api.open-meteo.com/v1/forecast"
            f"?latitude={float(latitude)}&longitude={float(longitude)}"
            f"&current_weather=true"
        )
    else:
        return {"ok": False, "error": "Provide 'latitude' and 'longitude' or a valid Open-Meteo 'endpoint'."}

    try:
        with httpx.Client(timeout=10.0) as client:
            resp = client.get(url)
            resp.raise_for_status()
            return {"ok": True, "url": url, "data": resp.json()}
    except Exception as exc:
        return {"ok": False, "error": f"HTTP API request failed: {exc}"}


class RegisteredTool:
    def __init__(
        self,
        name: str,
        description: str,
        input_schema: dict[str, Any],
        executor: Callable[[dict[str, Any], dict[str, Any] | None], dict[str, Any]],
    ) -> None:
        self.name = name
        self.description = description
        self.input_schema = input_schema
        self.executor = executor

    def to_spec(self, reason: str = "") -> ToolSpec:
        return ToolSpec(
            name=self.name,
            description=self.description,
            reason=reason,
            input_schema=self.input_schema,
        )

    def run(self, args: dict[str, Any], context: dict[str, Any] | None = None) -> dict[str, Any]:
        return self.executor(args, context)


TOOL_REGISTRY: dict[str, RegisteredTool] = {
    "csv_lookup": RegisteredTool(
        name="csv_lookup",
        description="Search structured rows in uploaded CSV files (catalogues, inventories, tables) by keyword or column.",
        input_schema={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Part number, name, or keyword to look up"},
                "column": {"type": "string", "description": "Optional specific column name"},
                "limit": {"type": "integer", "description": "Max rows to return (default 10)"},
            },
            "required": ["query"],
        },
        executor=execute_csv_lookup,
    ),
    "calculator": RegisteredTool(
        name="calculator",
        description="Evaluate arithmetic expressions accurately (totals, quantities, discounts, leave day calculations).",
        input_schema={
            "type": "object",
            "properties": {
                "expression": {"type": "string", "description": "Arithmetic expression, e.g. '12 * 45.50'"},
            },
            "required": ["expression"],
        },
        executor=execute_calculator,
    ),
    "public_http_api": RegisteredTool(
        name="public_http_api",
        description="Query the keyless Open-Meteo public HTTP API for live weather/marine conditions by latitude and longitude.",
        input_schema={
            "type": "object",
            "properties": {
                "latitude": {"type": "number", "description": "Latitude coordinate"},
                "longitude": {"type": "number", "description": "Longitude coordinate"},
            },
            "required": ["latitude", "longitude"],
        },
        executor=execute_public_http_api,
    ),
    "current_date": RegisteredTool(
        name="current_date",
        description="Get the current UTC date, day of week, and ISO timestamp for time-sensitive policy or schedule questions.",
        input_schema={"type": "object", "properties": {}, "required": []},
        executor=execute_current_date,
    ),
}


def get_tool(name: str) -> Optional[RegisteredTool]:
    return TOOL_REGISTRY.get(name)


def list_all_tools() -> list[ToolSpec]:
    return [t.to_spec() for t in TOOL_REGISTRY.values()]
