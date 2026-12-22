"""Benchmark instance records: prompt, assembly, loading, and validation."""
from __future__ import annotations

from typing import Sequence

from .cfg import accepts_emitted_cfg, base_cfg, functional_cfg, semantic_cfg
from .checking import check_functional, erase, infer_type
from .environment import SymbolCatalog, TypingEnvironment, lift, make_catalog, make_typing_env
from .lang import OP_DESCRIPTIONS, call_count, expr_depth, format_expr, parse_expr
from .seeding import seed_for
from .tasks import FunctionalTask

SCHEMA_VERSION = "scd-e0-1"


def make_question(task: FunctionalTask, catalog: SymbolCatalog, typing: TypingEnvironment) -> str:
    lines = [
        "Write one expression that solves the task below.",
        "All values are integers. Type labels are nominal: they do not change arithmetic.",
        "Each function takes two arguments; their types must match its signature in order.",
        "The final result may have any type.",
        "",
        f"Task: {task.description}",
        f"Each input independently ranges from {task.domain_min} to {task.domain_max}, inclusive.",
        "",
        "Variables (name: type; meaning):",
    ]
    for var in task.variables:
        lines.append(f"  {var.name}: {typing.variable_types[var.name]}; {var.meaning}")
    lines.extend(["", "Functions (name: input types -> result type; meaning):"])
    for fn, op in catalog.functions.items():
        sig = typing.function_types[fn]
        lines.append(f"  {fn}: ({sig.left}, {sig.right}) -> {sig.output}; {OP_DESCRIPTIONS[op]}")
    lines.extend(["", "Use only the declared variables and functions. Write a single expression "
                   "using function(argument, argument) syntax. No explanations, code fences, "
                   "operators, numeric literals, or additional text.", "Answer:"])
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
