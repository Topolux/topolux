"""Vegetation and band indices, and a small safe expression evaluator."""

from __future__ import annotations

import ast

import numpy as np

INDICES = {
    "ndvi": "(NIR - Red) / (NIR + Red)",
    "ndre": "(NIR - RedEdge) / (NIR + RedEdge)",
    "gndvi": "(NIR - Green) / (NIR + Green)",
    "savi": "1.5 * (NIR - Red) / (NIR + Red + 0.5)",
    "osavi": "(NIR - Red) / (NIR + Red + 0.16)",
    "lci": "(NIR - RedEdge) / (NIR + Red)",
    "ndwi": "(Green - NIR) / (Green + NIR)",
}

_OPS = {ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply, ast.Div: np.divide, ast.Pow: np.power}
_FUNCS = {"sqrt": np.sqrt, "abs": np.abs, "log": np.log, "exp": np.exp, "min": np.minimum, "max": np.maximum}


def parse_index(expr: str) -> ast.Expression:
    """Parse and check an index formula: band names, numbers, + - * / **, and a few functions."""
    tree = ast.parse(expr, mode="eval")
    for node in ast.walk(tree):
        ok = isinstance(node, (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Name, ast.Constant, ast.Load,
                               ast.USub, ast.UAdd, *_OPS))
        if isinstance(node, ast.Call):
            ok = isinstance(node.func, ast.Name) and node.func.id in _FUNCS and not node.keywords
        if isinstance(node, ast.Constant):
            ok = isinstance(node.value, (int, float))
        if not ok:
            raise ValueError(f"index formula {expr!r}: {type(node).__name__} is not allowed")
    return tree


def index_bands(expr: str) -> set[str]:
    tree = parse_index(expr)
    calls = {n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call)}
    return {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} - calls


def evaluate_index(expr: str, bands: dict[str, np.ndarray]) -> np.ndarray:
    """Evaluate ``expr`` on band arrays; division by zero gives NaN."""
    tree = parse_index(expr)

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant):
            return np.float32(n.value)
        if isinstance(n, ast.Name):
            if n.id not in bands:
                raise ValueError(f"index formula {expr!r} uses band {n.id!r}; bands: {sorted(bands)}")
            return bands[n.id]
        if isinstance(n, ast.UnaryOp):
            v = ev(n.operand)
            return -v if isinstance(n.op, ast.USub) else v
        if isinstance(n, ast.Call):
            return _FUNCS[n.func.id](*[ev(a) for a in n.args])
        return _OPS[type(n.op)](ev(n.left), ev(n.right))

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        out = np.asarray(ev(tree), dtype=np.float32)
    out[~np.isfinite(out)] = np.nan
    return out
