#!/usr/bin/env python3
"""SCD E0 benchmark generator: command-line entry point.

The implementation lives in the `scd_bench` package; see `scd_bench/cli.py`
for usage. Public names are re-exported here for backward compatibility.
"""
from __future__ import annotations

from scd_bench.cfg import (WHITESPACE_RULE, accepts_emitted_cfg, base_cfg, call_prod,  # noqa: F401
                           functional_cfg, literal, semantic_cfg)
from scd_bench.checking import (check_completion, check_functional, erase,  # noqa: F401
                                evaluate_functional, infer_type, test_inputs)
from scd_bench.cli import check_record, list_templates, main  # noqa: F401
from scd_bench.dataset import (SCHEMA_VERSION, load_instance, make_instance,  # noqa: F401
                               make_question, validate_instance)
from scd_bench.environment import (Signature, SymbolCatalog, TypingEnvironment, lift,  # noqa: F401
                                   make_catalog, make_typing_env)
from scd_bench.export import generate_dataset  # noqa: F401
from scd_bench.lang import (IDENT, OP_DESCRIPTIONS, OPERATIONS, WS, Call, Expr, Var,  # noqa: F401
                            call_count, expr_depth, format_expr, lex, parse_expr, rename_vars,
                            used_ops, used_vars)
from scd_bench.seeding import seed_for  # noqa: F401
from scd_bench.selftest import self_test  # noqa: F401
from scd_bench.tasks import (TEMPLATES, FunctionalTask, TaskTemplate, Variable,  # noqa: F401
                             eligible_templates, make_functional_task, sample_templates, template)

if __name__ == "__main__":
    main()
