"""CFG materializers (XGrammar/GBNF dialect) and an independent recognizer.

Grammar version 2 (bounded whitespace): every `ws` position admits at most one
space, and the root has no leading or trailing whitespace. A complete
expression therefore admits only end-of-sequence, so constrained decoding
cannot run on by emitting whitespace. Version 1 used `ws ::= [ \t\r\n]*` and
`root ::= ws expr ws`. Nesting depth is unrestricted in both versions.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from typing import Iterable

from .environment import SymbolCatalog, TypingEnvironment
from .lang import IDENT, WS

GRAMMAR_VERSION = 2


def literal(s: str) -> str:
    return json.dumps(s, ensure_ascii=True)


def call_prod(fn: str, left: str, right: str) -> str:
    return f'{literal(fn)} ws "(" ws {left} ws "," ws {right} ws ")"'


WHITESPACE_RULE = 'ws ::= " "?'


def functional_cfg(variables: Iterable[str], ops: Iterable[str]) -> str:
    productions = [literal(v) for v in variables] + [call_prod(op, "fexpr", "fexpr") for op in ops]
    return "\n".join(["root ::= fexpr", "fexpr ::= " + " | ".join(productions),
                      WHITESPACE_RULE]) + "\n"


def base_cfg(catalog: SymbolCatalog) -> str:
    productions = [literal(v) for v in catalog.variables]
    productions += [call_prod(fn, "expr", "expr") for fn in catalog.functions]
    return "\n".join(["root ::= expr", "expr ::= " + " | ".join(productions),
                      WHITESPACE_RULE]) + "\n"


def semantic_cfg(typing: TypingEnvironment) -> str:
    nonterm = {t: "expr_" + t for t in typing.types}
    productions = {t: [] for t in typing.types}
    for var, t in typing.variable_types.items():
        productions[t].append(literal(var))
    for f, sig in typing.function_types.items():
        productions[sig.output].append(call_prod(f, nonterm[sig.left], nonterm[sig.right]))
    root = "root ::= " + " | ".join(nonterm[t] for t in typing.types)
    rules = [root]
    for t in typing.types:
        if not productions[t]:
            raise ValueError(f"uninhabited type {t}; generation requires an inhabitant")
        rules.append(f"{nonterm[t]} ::= " + " | ".join(productions[t]))
    return "\n".join(rules + [WHITESPACE_RULE]) + "\n"


# ---------- Independent recognizer for the emitted simple EBNF fragment ----------
# This is a test oracle for emitted grammar *text*, not a production enforcer.
# It supports the non-left-recursive structure emitted above. The text is split
# into identifiers, punctuation, and single whitespace characters; `ws` matches
# no token or one " " token. This is exact for the emitted grammars because
# adjacent literals are always separated by punctuation.


def _lex_keep_ws(text: str) -> list[str] | None:
    tokens: list[str] = []
    i = 0
    while i < len(text):
        if text[i] in WS or text[i] in "(),":
            tokens.append(text[i])
            i += 1
        else:
            m = IDENT.match(text, i)
            if m is None:
                return None
            tokens.append(m.group())
            i = m.end()
    return tokens


def accepts_emitted_cfg(grammar: str, text: str) -> bool:
    tokens = _lex_keep_ws(text)
    if tokens is None:
        return False
    rules = {}
    token_rx = re.compile(r'"(?:\\.|[^"\\])*"|[A-Za-z_][A-Za-z0-9_]*')
    for line in grammar.splitlines():
        lhs, rhs = line.split("::=", 1)
        lhs = lhs.strip()
        if lhs == "ws":
            if line != WHITESPACE_RULE:
                raise ValueError("unrecognized whitespace rule")
            continue
        alts = []
        for rhs_alt in rhs.split("|"):
            rhs_symbols = []
            for m in token_rx.finditer(rhs_alt):
                s = m.group()
                rhs_symbols.append((True, json.loads(s)) if s.startswith('"') else (False, s))
            alts.append(rhs_symbols)
        rules[lhs] = alts

    @lru_cache(maxsize=None)
    def match(rule: str, start: int) -> frozenset[int]:
        ends = set()
        for production in rules[rule]:
            positions = {start}
            for terminal, symbol in production:
                nxt = set()
                for pos in positions:
                    if terminal:
                        if pos < len(tokens) and tokens[pos] == symbol:
                            nxt.add(pos + 1)
                    elif symbol == "ws":
                        nxt.add(pos)
                        if pos < len(tokens) and tokens[pos] == " ":
                            nxt.add(pos + 1)
                    else:
                        nxt.update(match(symbol, pos))
                positions = nxt
                if not positions:
                    break
            ends.update(positions)
        return frozenset(ends)
    return len(tokens) in match("root", 0)
