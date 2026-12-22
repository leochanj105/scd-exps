"""Independent functional and type checkers.

Functional checking (evaluate_functional, erase, test_inputs, check_functional)
takes no typing environment, so static types cannot influence F.
"""
from __future__ import annotations

import itertools
import random
from typing import Iterable, Iterator, Mapping

from .environment import SymbolCatalog, TypingEnvironment
from .lang import OPERATIONS, Call, Expr, Var, call_count, expr_depth, parse_expr, used_vars
from .tasks import FunctionalTask


# ---------- Functional checking: no typing data ----------

def evaluate_functional(expr: Expr, values: Mapping[str, int],
                        operations: Mapping[str, str] | None = None) -> int:
    """No semantic typing information is accepted by this evaluator."""
    if isinstance(expr, Var):
        return values[expr.name]
    op = expr.name if operations is None else operations[expr.name]
    return OPERATIONS[op](evaluate_functional(expr.left, values, operations),
                          evaluate_functional(expr.right, values, operations))


def erase(expr: Expr, catalog: SymbolCatalog) -> Expr:
    if isinstance(expr, Var):
        return expr
    return Call(catalog.functions[expr.name], erase(expr.left, catalog), erase(expr.right, catalog))


def test_inputs(task: FunctionalTask, names: Iterable[str]) -> Iterator[dict[str, int]]:
    # Name order and seeds depend only on the functional task.
    names = tuple(sorted(names))
    values = range(task.domain_min, task.domain_max + 1)
    if task.test_samples:
        rng = random.Random(task.test_seed)
        for _ in range(task.test_samples):
            yield dict(zip(names, (rng.choice(values) for _ in names)))
    else:
        for point in itertools.product(values, repeat=len(names)):
            yield dict(zip(names, point))


def check_functional(expr: Expr, task: FunctionalTask, catalog: SymbolCatalog) -> bool:
    # Type errors cannot influence F. All syntactically well-formed declared
    # expressions can be evaluated, regardless of their static type.
    functional = erase(expr, catalog)
    names = used_vars(functional) | used_vars(task.reference)
    # Sampled mode uses *all* declared variable names so the sample assignments
    # are identical for every candidate, independent of the candidate's AST.
    if task.test_samples:
        names = frozenset(v.name for v in task.variables)
    for point in test_inputs(task, names):
        if evaluate_functional(functional, point) != evaluate_functional(task.reference, point):
            return False
    return True


# ---------- Type checking ----------

def infer_type(expr: Expr, typing: TypingEnvironment) -> str | None:
    if isinstance(expr, Var):
        return typing.variable_types.get(expr.name)
    sig = typing.function_types.get(expr.name)
    if sig is None:
        return None
    left = infer_type(expr.left, typing)
    right = infer_type(expr.right, typing)
    return sig.output if (left, right) == (sig.left, sig.right) else None


# ---------- Combined G/C/F scoring ----------

def check_completion(completion: str, task: FunctionalTask, catalog: SymbolCatalog,
                     typing: TypingEnvironment) -> dict:
    try:
        ast = parse_expr(completion, catalog.variables, catalog.functions)
    except (ValueError, RecursionError) as e:
        return {"G": False, "C": None, "F": None, "CF": False, "error": str(e)}
    t = infer_type(ast, typing)
    c = t is not None
    f = check_functional(ast, task, catalog)
    return {"G": True, "C": c, "F": f, "CF": c and f,
            "inferred_type": t, "calls": call_count(ast), "depth": expr_depth(ast)}
