"""Semantic environments: symbol catalogs and nominal typing environments.

Generators here receive only variable names, never a task's description,
reference AST, evaluation domain, or tests.
"""
from __future__ import annotations

import collections
import dataclasses
import itertools
import random
from typing import Iterable, Sequence

from .lang import IDENT, OPERATIONS, Call, Expr, Var


# ---------- Catalog generation: abstract operation labels only ----------

@dataclasses.dataclass(frozen=True)
class SymbolCatalog:
    variables: tuple[str, ...]
    functions: dict[str, str]  # symbol -> underlying operation

    def to_dict(self) -> dict:
        return {"variables": list(self.variables), "functions": self.functions}

    @classmethod
    def from_dict(cls, d: dict) -> SymbolCatalog:
        return cls(tuple(d["variables"]), dict(d["functions"]))


def make_catalog(variables: Iterable[str], ops: Sequence[str], ntypes: int,
                 seed: int, style: str) -> SymbolCatalog:
    if ntypes < 1 or style not in {"named", "opaque"}:
        raise ValueError("invalid catalog style or type count")
    rng = random.Random(seed)
    ops = tuple(ops)
    if not ops or len(ops) != len(set(ops)) or not set(ops) <= OPERATIONS.keys():
        raise ValueError("catalog operations must be distinct supported operations")
    count = ntypes**2
    aliases = {}
    opaque = [f"f{i+1:03d}" for i in range(len(ops) * count)]
    rng.shuffle(opaque)
    for op in ops:
        for i in range(count):
            name = f"{op}{i+1}" if style == "named" else opaque.pop()
            aliases[name] = op
    pairs = list(aliases.items())
    rng.shuffle(pairs)
    vs = tuple(variables)
    if len(vs) != len(set(vs)) or set(vs) & aliases.keys():
        raise ValueError("duplicate or overlapping variable/function names")
    if any(not IDENT.fullmatch(s) for s in (*vs, *aliases)):
        raise ValueError("symbol is not a supported identifier")
    return SymbolCatalog(vs, dict(pairs))


# ---------- Typing environment generation ----------

@dataclasses.dataclass(frozen=True)
class Signature:
    left: str
    right: str
    output: str


@dataclasses.dataclass(frozen=True)
class TypingEnvironment:
    types: tuple[str, ...]
    variable_types: dict[str, str]
    function_types: dict[str, Signature]

    def to_dict(self) -> dict:
        return {
            "types": list(self.types),
            "variable_types": self.variable_types,
            "function_types": {
                f: {"args": [sig.left, sig.right], "returns": sig.output}
                for f, sig in self.function_types.items()
            },
        }

    @classmethod
    def from_dict(cls, d: dict) -> TypingEnvironment:
        return cls(tuple(d["types"]), dict(d["variable_types"]),
                   {f: Signature(*sig["args"], sig["returns"]) for f, sig in d["function_types"].items()})


def make_typing_env(catalog: SymbolCatalog, ntypes: int, seed: int,
                    return_style: str = "balanced") -> TypingEnvironment:
    if return_style not in {"balanced", "random"}:
        raise ValueError("unknown return-style")
    if not 1 <= ntypes <= 26 or len(catalog.variables) < ntypes:
        raise ValueError("Each type must have a variable inhabitant; use more variables or fewer types")
    rng = random.Random(seed)
    types = tuple(chr(ord("A") + i) for i in range(ntypes))
    assigned = list(types) + [rng.choice(types) for _ in range(len(catalog.variables) - ntypes)]
    rng.shuffle(assigned)
    var_types = dict(zip(catalog.variables, assigned))
    by_op: dict[str, list[str]] = collections.defaultdict(list)
    for fn, op in catalog.functions.items():
        by_op[op].append(fn)
    signatures = {}
    for op, names in by_op.items():
        pairs = list(itertools.product(types, repeat=2))
        if len(names) != len(pairs):
            raise ValueError(f"{op}: expected exactly one alias per ordered type pair")
        rng.shuffle(pairs)
        returns = (list(types) * ntypes if return_style == "balanced"
                   else [rng.choice(types) for _ in pairs])
        rng.shuffle(returns)
        for name, (left, right), output in zip(names, pairs, returns):
            signatures[name] = Signature(left, right, output)
    return TypingEnvironment(types, var_types, signatures)


# ---------- Typed lifting of a functional AST ----------

def lift(reference: Expr, catalog: SymbolCatalog, typing: TypingEnvironment) -> tuple[Expr, str]:
    table: dict[tuple[str, str, str], tuple[str, str]] = {}
    for alias, sig in typing.function_types.items():
        key = catalog.functions[alias], sig.left, sig.right
        if key in table:
            raise ValueError(f"duplicate alias for {key}")
        table[key] = alias, sig.output

    def rec(expr: Expr) -> tuple[Expr, str]:
        if isinstance(expr, Var):
            return expr, typing.variable_types[expr.name]
        l, lt = rec(expr.left)
        r, rt = rec(expr.right)
        fn, out = table[(expr.name, lt, rt)]
        return Call(fn, l, r), out
    return rec(reference)
