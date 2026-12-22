"""Benchmark instance records: prompt, assembly, loading, and validation."""
from __future__ import annotations

from typing import Sequence

from .cfg import GRAMMAR_VERSION, accepts_emitted_cfg, base_cfg, functional_cfg, semantic_cfg
from .checking import check_functional, erase, infer_type
from .environment import SymbolCatalog, TypingEnvironment, lift, make_catalog, make_typing_env
from .lang import OP_DESCRIPTIONS, call_count, expr_depth, format_expr, parse_expr
from .seeding import seed_for
from .tasks import FunctionalTask

SCHEMA_VERSION = "scd-e0-3"  # e0-2: grammar version 2 (bounded whitespace); e0-3: prompt_version field


# Prompt version 2: states that functions already exist (compose, never define),
# requires exactly one expression and nothing else, and includes one worked
# example on a separate toy task. Version 1 had neither the example nor the
# explicit "already exist / stop" rules.
PROMPT_VERSION = 2

# Worked example: a separate toy task with its own type and symbol names, which
# must not occur in any actual task (checked in make_question). The self-test
# type-checks EXAMPLE_ANSWER and evaluates it against EXAMPLE_REFERENCE.
EXAMPLE_TASK = "Add the weights of the two boxes, then subtract the packaging weight."
EXAMPLE_VARIABLES = (("box_a", "Red", "weight of box A"), ("box_b", "Blue", "weight of box B"),
                     ("packing", "Red", "packaging weight"))
EXAMPLE_FUNCTIONS = (("plus_rb", "Red", "Blue", "Red", "add"), ("plus_br", "Blue", "Red", "Blue", "add"),
                     ("minus_rr", "Red", "Red", "Blue", "sub"), ("minus_br", "Blue", "Red", "Red", "sub"))
EXAMPLE_ANSWER = "minus_rr(plus_rb(box_a, box_b), packing)"
EXAMPLE_REFERENCE = "sub(add(box_a, box_b), packing)"


def example_names() -> frozenset[str]:
    return frozenset([v[0] for v in EXAMPLE_VARIABLES] + [f[0] for f in EXAMPLE_FUNCTIONS]
                     + [t for v in EXAMPLE_VARIABLES for t in v[1:2]])


def _declarations(variables, functions) -> list[str]:
    lines = ["Variables (name: type; meaning):"]
    lines += [f"  {name}: {typ}; {meaning}" for name, typ, meaning in variables]
    lines += ["Functions (name: input types -> result type; meaning):"]
    lines += [f"  {fn}: ({left}, {right}) -> {out}; {OP_DESCRIPTIONS[op]}" for fn, left, right, out, op in functions]
    return lines


def make_question(task: FunctionalTask, catalog: SymbolCatalog, typing: TypingEnvironment) -> str:
    clash = example_names() & (set(catalog.variables) | set(catalog.functions) | set(typing.types))
    if clash:
        raise ValueError(f"worked-example names clash with the task: {sorted(clash)}")
    variables = [(v.name, typing.variable_types[v.name], v.meaning) for v in task.variables]
    functions = [(fn, typing.function_types[fn].left, typing.function_types[fn].right,
                  typing.function_types[fn].output, op) for fn, op in catalog.functions.items()]
    lines = [
        "Write one expression that solves the actual task below by composing calls to its listed functions.",
        "",
        "Rules:",
        "- All listed functions already exist. Call them; never define or implement a function.",
        "- Write exactly one expression of the form function(argument, argument), nested as needed.",
        "  Each argument is a declared variable or another call.",
        "- Use only the variable and function names declared for the actual task.",
        "- All values are integers. Type labels are nominal: they do not change arithmetic.",
        "- Each function takes two arguments whose types must match its signature, in order.",
        "  The final result may have any type.",
        "- Output only the expression: no explanations, code fences, definitions, infix operators",
        "  (such as + - * /), numeric literals, or any other text. Stop immediately after the expression.",
        "",
        "=== Example (a separate toy task; its names do not exist in the actual task) ===",
        f"Task: {EXAMPLE_TASK}",
        *_declarations(EXAMPLE_VARIABLES, EXAMPLE_FUNCTIONS),
        f"Answer: {EXAMPLE_ANSWER}",
        "=== End of example ===",
        "",
        "=== Actual task ===",
        f"Task: {task.description}",
        f"Each input independently ranges from {task.domain_min} to {task.domain_max}, inclusive.",
        *_declarations(variables, functions),
        "",
        "Answer:",
    ]
    return "\n".join(lines)


def make_instance(task: FunctionalTask, *, task_idx: int, world_idx: int, functional_seed: int,
                  semantic_seed: int, ntypes: int, ops: Sequence[str], symbol_style: str,
                  return_style: str) -> dict:
    # The semantic world gets only task variable names, never its description,
    # reference AST, evaluation domain, or tests.
    catalog_seed = seed_for(semantic_seed, "catalog", task_idx, world_idx)
    typing_seed = seed_for(semantic_seed, "typing", task_idx, world_idx)
    catalog = make_catalog((v.name for v in task.variables), ops, ntypes, catalog_seed, symbol_style)
    typing = make_typing_env(catalog, ntypes, typing_seed, return_style)
    answer, result_type = lift(task.reference, catalog, typing)
    return {
        "schema_version": SCHEMA_VERSION,
        "grammar_version": GRAMMAR_VERSION,
        "prompt_version": PROMPT_VERSION,
        "id": f"task_{task_idx:04d}_world_{world_idx:03d}",
        "task_id": f"task_{task_idx:04d}",
        "world_index": world_idx,
        "functional_seed": functional_seed,
        "catalog_seed": catalog_seed,
        "semantic_seed": typing_seed,
        "question": make_question(task, catalog, typing),
        "answer": format_expr(answer),
        "grammars": {"base": base_cfg(catalog), "scd": semantic_cfg(typing),
                     "functional": functional_cfg(catalog.variables, ops)},
        "functional_task": task.to_dict(),
        "symbol_catalog": catalog.to_dict(),
        "typing_environment": typing.to_dict(),
        "reference_type": result_type,
        "complexity": {"types": ntypes, "variables": len(catalog.variables),
                       "function_symbols": len(catalog.functions),
                       "reference_calls": call_count(task.reference),
                       "reference_depth": expr_depth(task.reference)},
    }


def load_instance(record: dict) -> tuple[FunctionalTask, SymbolCatalog, TypingEnvironment]:
    return (FunctionalTask.from_dict(record["functional_task"]),
            SymbolCatalog.from_dict(record["symbol_catalog"]),
            TypingEnvironment.from_dict(record["typing_environment"]))


def validate_instance(row: dict, xgrammar: bool = False) -> None:
    assert row["grammar_version"] == GRAMMAR_VERSION
    task, catalog, typing = load_instance(row)
    ast = parse_expr(row["answer"], catalog.variables, catalog.functions)
    assert erase(ast, catalog) == task.reference
    assert infer_type(ast, typing) == row["reference_type"]
    assert check_functional(ast, task, catalog)
    assert accepts_emitted_cfg(row["grammars"]["base"], row["answer"])
    assert accepts_emitted_cfg(row["grammars"]["scd"], row["answer"])
    assert accepts_emitted_cfg(row["grammars"]["functional"], format_expr(task.reference))
    if xgrammar:
        import xgrammar as xgr
        for grammar in row["grammars"].values():
            xgr.Grammar.from_ebnf(grammar)
