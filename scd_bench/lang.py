"""Base expression language: operations, AST, parser, and structural operations."""
from __future__ import annotations

import dataclasses
import re
from typing import Callable, Iterable, Mapping

OPERATIONS: dict[str, Callable[[int, int], int]] = {
    "add": lambda a, b: a + b,
    "sub": lambda a, b: a - b,
    "mul": lambda a, b: a * b,
    "min": min,
    "max": max,
}
OP_DESCRIPTIONS = {
    "add": "addition: first + second",
    "sub": "subtraction: first - second",
    "mul": "multiplication: first * second",
    "min": "minimum of the two arguments",
    "max": "maximum of the two arguments",
}
IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
WS = " \t\r\n"


@dataclasses.dataclass(frozen=True)
class Var:
    name: str


@dataclasses.dataclass(frozen=True)
class Call:
    name: str
    left: Expr
    right: Expr


Expr = Var | Call


def format_expr(expr: Expr) -> str:
    if isinstance(expr, Var):
        return expr.name
    return f"{expr.name}({format_expr(expr.left)}, {format_expr(expr.right)})"


def lex(text: str) -> list[str]:
    result: list[str] = []
    i = 0
    while i < len(text):
        if text[i] in WS:
            i += 1
        elif text[i] in "(),":
            result.append(text[i])
            i += 1
        else:
            m = IDENT.match(text, i)
            if m is None:
                raise ValueError(f"invalid character at offset {i}")
            result.append(m.group())
            i = m.end()
    return result


def parse_expr(text: str, variables: Iterable[str], functions: Iterable[str]) -> Expr:
    """Exact base-language parser: defined symbols, binary calls, one AST."""
    vs, fs = frozenset(variables), frozenset(functions)
    tokens = lex(text)
    pos = 0

    def expect(token: str) -> None:
        nonlocal pos
        if pos >= len(tokens) or tokens[pos] != token:
            raise ValueError(f"expected {token!r} at token {pos}")
        pos += 1

    def parse() -> Expr:
        nonlocal pos
        if pos >= len(tokens):
            raise ValueError("unexpected end of input")
        symbol = tokens[pos]
        pos += 1
        if symbol in vs:
            return Var(symbol)
        if symbol not in fs:
            raise ValueError(f"unknown symbol {symbol!r}")
        expect("(")
        left = parse()
        expect(",")
        right = parse()
        expect(")")
        return Call(symbol, left, right)

    expr = parse()
    if pos != len(tokens):
        raise ValueError("trailing content after expression")
    return expr


def call_count(expr: Expr) -> int:
    return 0 if isinstance(expr, Var) else 1 + call_count(expr.left) + call_count(expr.right)


def expr_depth(expr: Expr) -> int:
    return 0 if isinstance(expr, Var) else 1 + max(expr_depth(expr.left), expr_depth(expr.right))


def used_vars(expr: Expr) -> frozenset[str]:
    return frozenset([expr.name]) if isinstance(expr, Var) else used_vars(expr.left) | used_vars(expr.right)


def used_ops(expr: Expr) -> frozenset[str]:
    return frozenset() if isinstance(expr, Var) else frozenset([expr.name]) | used_ops(expr.left) | used_ops(expr.right)


def rename_vars(expr: Expr, names: Mapping[str, str]) -> Expr:
    if isinstance(expr, Var):
        return Var(names[expr.name])
    return Call(expr.name, rename_vars(expr.left, names), rename_vars(expr.right, names))
