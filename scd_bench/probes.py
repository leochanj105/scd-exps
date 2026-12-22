"""Probe answers with known expected outcomes, built from one instance record.

Standard library only. Used to test real grammar engines and the checker on
every record before inference: each probe states which grammars must accept it
and which G/C/F scores check_completion() must give.
"""
from __future__ import annotations

import dataclasses

from .checking import check_functional, erase, infer_type
from .dataset import load_instance
from .environment import lift
from .lang import Call, Expr, Var, format_expr, parse_expr

COMMUTATIVE = ("add", "mul", "min", "max")


@dataclasses.dataclass(frozen=True)
class Probe:
    kind: str            # reference | wrong_type | wrong_function | alternative_correct |
                         # whitespace_ok | whitespace_reject | invalid_syntax
    text: str
    base_accepts: bool   # full-string acceptance expected from grammars.base
    scd_accepts: bool    # full-string acceptance expected from grammars.scd
    expected: dict       # expected subset of check_completion() output


def _nodes(expr: Expr, path: tuple[int, ...] = ()):
    yield path, expr
    if isinstance(expr, Call):
        yield from _nodes(expr.left, path + (0,))
        yield from _nodes(expr.right, path + (1,))


def _replace(expr: Expr, path: tuple[int, ...], new: Expr) -> Expr:
    if not path:
        return new
    assert isinstance(expr, Call)
    if path[0] == 0:
        return Call(expr.name, _replace(expr.left, path[1:], new), expr.right)
    return Call(expr.name, expr.left, _replace(expr.right, path[1:], new))


def make_probes(row: dict) -> list[Probe]:
    task, catalog, typing = load_instance(row)
    reference = parse_expr(row["answer"], catalog.variables, catalog.functions)
    functional = erase(reference, catalog)
    ops = sorted(set(catalog.functions.values()))
    probes = [Probe("reference", row["answer"], True, True, {"G": True, "C": True, "F": True, "CF": True})]

    # Wrong type: same operation at the root, different argument-type pair.
    # One alias exists per ordered type pair, so the arguments no longer match.
    assert isinstance(reference, Call)
    root_op = catalog.functions[reference.name]
    root_sig = typing.function_types[reference.name]
    for alias, op in catalog.functions.items():
        sig = typing.function_types[alias]
        if op == root_op and (sig.left, sig.right) != (root_sig.left, root_sig.right):
            wrong = Call(alias, reference.left, reference.right)
            assert infer_type(wrong, typing) is None
            probes.append(Probe("wrong_type", format_expr(wrong), True, False,
                                {"G": True, "C": False, "F": True, "CF": False}))
            break

    # Wrong function: change one operation, re-type with lift (so C holds),
    # and keep the first variant that is functionally different on the domain.
    found = False
    for path, node in _nodes(functional):
        if not isinstance(node, Call):
            continue
        for op in ops:
            if op == node.name:
                continue
            candidate, _ = lift(_replace(functional, path, Call(op, node.left, node.right)), catalog, typing)
            if not check_functional(candidate, task, catalog):
                probes.append(Probe("wrong_function", format_expr(candidate), True, True,
                                    {"G": True, "C": True, "F": False, "CF": False}))
                found = True
                break
        if found:
            break

    # Alternative correct answer: swap the arguments of a commutative call;
    # if none differs, wrap the whole expression as max(e, e).
    alternative = None
    for path, node in _nodes(functional):
        if isinstance(node, Call) and node.name in COMMUTATIVE and node.left != node.right:
            alternative = _replace(functional, path, Call(node.name, node.right, node.left))
            break
    if alternative is None:
        idem = next(op for op in ("max", "min") if op in ops)
        alternative = Call(idem, functional, functional)
    alt_typed, _ = lift(alternative, catalog, typing)
    alt_text = format_expr(alt_typed)
    assert alt_text != row["answer"]
    probes.append(Probe("alternative_correct", alt_text, True, True,
                        {"G": True, "C": True, "F": True, "CF": True}))

    # Bounded whitespace (grammar version 2): at most one space per position,
    # none around the root. The checker ignores whitespace, so all score CF.
    ans = row["answer"]
    good = {"G": True, "C": True, "F": True, "CF": True}
    for ok in (ans.replace(" ", ""), ans.replace("(", "( ").replace(",", " ,").replace(")", " )")):
        probes.append(Probe("whitespace_ok", ok, True, True, good))
    for ws_bad in (ans + " ", " " + ans, ans + "\n", ans.replace(", ", ",  ", 1), ans.replace(", ", ",\n", 1)):
        probes.append(Probe("whitespace_reject", ws_bad, False, False, good))

    # Invalid syntax: rejected by both grammars and by the parser.
    v0, v1 = catalog.variables[0], catalog.variables[-1]
    for bad in ["", row["answer"] + " garbage", row["answer"] + ",", f"{v0} - {v1}",
                row["answer"] + "\nExplanation: this solves the task.",
                "```\n" + row["answer"] + "\n```", "undefined(" + v0 + ", " + v1 + ")"]:
        probes.append(Probe("invalid_syntax", bad, False, False, {"G": False}))
    return probes
