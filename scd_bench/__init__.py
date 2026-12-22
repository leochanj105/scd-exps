"""SCD E0 benchmark generator package (Python 3.10+, standard library only).

Modules, in dependency order:
    lang         expression language: operations, AST, parser, structural helpers
    seeding      process-stable seed derivation
    tasks        functional task templates and concrete functional tasks (no typing)
    environment  symbol catalogs, nominal typing environments, typed lifting
    cfg          EBNF materializers and an independent recognizer for them
    checking     functional checking (typing-free) and type checking
    dataset      prompts, instance records, loading and validation
    export       the `generate` pipeline that writes a dataset to disk
    selftest     model-free validation
    cli          command-line interface
"""
