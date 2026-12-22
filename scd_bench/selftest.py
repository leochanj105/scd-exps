"""Model-free validation of every template, paired typed worlds, and random ASTs."""
from __future__ import annotations

import collections
import itertools
import random
from typing import Sequence

from .cfg import accepts_emitted_cfg
from .checking import check_completion, check_functional, erase, infer_type
from .dataset import load_instance, make_instance, validate_instance
from .environment import lift
from .lang import OPERATIONS, Call, Expr, Var, call_count, expr_depth, format_expr, parse_expr, used_ops, used_vars
from .tasks import TEMPLATES, make_functional_task


def self_test(_args) -> None:
    # Test every template, paired semantic worlds, and random ASTs. In
    # particular, use the emitted grammar text as an independent test oracle.
    seen = set()
    for t in TEMPLATES:
        assert t.name not in seen
        seen.add(t.name)
        assert used_vars(t.reference) == {v.name for v in t.roles}
        assert used_ops(t.reference) <= set(OPERATIONS)
        assert call_count(t.reference) >= 2
    rng = random.Random(1012)
    checked = 0
    ws_checked = 0
    for i, t in enumerate(TEMPLATES):
        task = make_functional_task(t, 123 + i, variable_style="opaque",
                                    distractor_vars=2, domain_min=0, domain_max=3, test_samples=0)
        for k in (2, 3, 4):
            row = make_instance(task, task_idx=i, world_idx=0, functional_seed=123 + i,
                                semantic_seed=456, ntypes=k, ops=tuple(OPERATIONS),
                                symbol_style="opaque", return_style="balanced")
            validate_instance(row)
            ft, cat, ty = load_instance(row)
            assert ft == task
            for op in OPERATIONS:
                fns = [f for f, o in cat.functions.items() if o == op]
                signatures = [ty.function_types[f] for f in fns]
                assert {(s.left, s.right) for s in signatures} == set(itertools.product(ty.types, repeat=2))
                assert collections.Counter(s.output for s in signatures) == {v: k for v in ty.types}
            good = parse_expr(row["answer"], cat.variables, cat.functions)
            assert isinstance(good, Call)
            # Change only the chosen variant of a root operation. The erased
            # expression must be identical, but a different input pair violates C.
            bad_alias = next(f for f, op in cat.functions.items()
                             if f != good.name and op == cat.functions[good.name])
            wrong_type = Call(bad_alias, good.left, good.right)
            out = format_expr(wrong_type)
            assert erase(wrong_type, cat) == ft.reference
            assert check_completion(out, ft, cat, ty) == {
                "G": True, "C": False, "F": True, "CF": False, "inferred_type": None,
                "calls": call_count(good), "depth": expr_depth(good)}
            assert accepts_emitted_cfg(row["grammars"]["base"], out)
            assert not accepts_emitted_cfg(row["grammars"]["scd"], out)

            def random_expr(depth: int, names: Sequence[str]) -> Expr:
                if depth == 0 or rng.random() < .25:
                    return Var(rng.choice(cat.variables))
                return Call(rng.choice(names), random_expr(depth - 1, names),
                            random_expr(depth - 1, names))
            for _ in range(10):
                # Random well-formed output: typed grammar equals independent
                # checker. Random functional AST: valid lift with exact erasure.
                a = random_expr(3, tuple(cat.functions))
                rendered = format_expr(a)
                assert accepts_emitted_cfg(row["grammars"]["base"], rendered)
                assert accepts_emitted_cfg(row["grammars"]["scd"], rendered) == (infer_type(a, ty) is not None)
                fa = random_expr(3, tuple(OPERATIONS))
                la, typ = lift(fa, cat, ty)
                assert erase(la, cat) == fa and infer_type(la, ty) == typ
                assert accepts_emitted_cfg(row["grammars"]["scd"], format_expr(la))
                checked += 1
            for bad in ["", "undefined()", row["answer"] + " garbage",
                        row["answer"] + ",", row["answer"] + "\u00a0"]:
                assert not accepts_emitted_cfg(row["grammars"]["base"], bad)
                assert not check_completion(bad, ft, cat, ty)["G"]
            # Bounded whitespace (grammar version 2): at most one space per
            # position, none around the root. The checker stays whitespace-
            # insensitive, so these strings still score G=C=F=True.
            compact = row["answer"].replace(" ", "")
            spaced = row["answer"].replace("(", "( ").replace(",", " ,").replace(")", " )")
            for ok in (compact, spaced):
                for name in ("base", "scd"):
                    assert accepts_emitted_cfg(row["grammars"][name], ok)
            for ws_bad in (row["answer"] + " ", " " + row["answer"], row["answer"] + "\n",
                           row["answer"].replace(", ", ",  ", 1), row["answer"].replace(", ", ",\n", 1)):
                for name in ("base", "scd"):
                    assert not accepts_emitted_cfg(row["grammars"][name], ws_bad)
                assert check_completion(ws_bad, ft, cat, ty)["CF"]
                ws_checked += 1
    # The prompt's worked example is well typed and computes its stated reference.
    from .dataset import (EXAMPLE_ANSWER, EXAMPLE_FUNCTIONS, EXAMPLE_REFERENCE, EXAMPLE_VARIABLES,
                          example_names)
    from .environment import Signature, SymbolCatalog, TypingEnvironment
    ex_cat = SymbolCatalog(tuple(v[0] for v in EXAMPLE_VARIABLES), {f[0]: f[4] for f in EXAMPLE_FUNCTIONS})
    ex_ty = TypingEnvironment(("Red", "Blue"), {v[0]: v[1] for v in EXAMPLE_VARIABLES},
                              {f[0]: Signature(f[1], f[2], f[3]) for f in EXAMPLE_FUNCTIONS})
    ex = parse_expr(EXAMPLE_ANSWER, ex_cat.variables, ex_cat.functions)
    assert infer_type(ex, ex_ty) is not None
    assert erase(ex, ex_cat) == parse_expr(EXAMPLE_REFERENCE, ex_cat.variables, OPERATIONS)
    for t in TEMPLATES:  # example names never collide with template variable names
        assert not example_names() & {v.name for v in t.roles}
    # Exact function evaluation accepts alternative ASTs, not string matches.
    t = next(t for t in TEMPLATES if t.name == "range_two")
    task = make_functional_task(t, 1, variable_style="named", distractor_vars=0,
                                domain_min=-3, domain_max=3, test_samples=0)
    row = make_instance(task, task_idx=0, world_idx=0, functional_seed=1,
                        semantic_seed=2, ntypes=2, ops=tuple(OPERATIONS),
                        symbol_style="named", return_style="random")
    ft, cat, ty = load_instance(row)
    alternate = parse_expr("sub(max(y,x), min(y,x))", cat.variables, OPERATIONS)
    alt, _ = lift(alternate, cat, ty)
    assert format_expr(alt) != row["answer"]
    assert check_functional(alt, ft, cat)
    assert check_completion("x", ft, cat, ty)["F"] is False
    assert row == make_instance(task, task_idx=0, world_idx=0, functional_seed=1,
                               semantic_seed=2, ntypes=2, ops=tuple(OPERATIONS),
                               symbol_style="named", return_style="random")
    print(f"PASS: {len(TEMPLATES)} templates; {len(TEMPLATES)*3} typed worlds; "
          f"{checked} randomized grammar/type and lifting checks; {ws_checked} bounded-whitespace "
          "rejections; invalid syntax; "
          "type-invalid functional-correct examples; alternative functional solutions; reproducibility.")
