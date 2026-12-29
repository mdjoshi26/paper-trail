from __future__ import annotations

import ast
import re
from dataclasses import dataclass


@dataclass(slots=True)
class CodeInspection:
    language: str
    valid: bool
    facts: list[str]
    error: str | None = None


def inspect_code(query: str) -> CodeInspection:
    blocks = re.findall(r"```([a-zA-Z0-9_+-]*)\n(.*?)```", query, flags=re.DOTALL)
    if not blocks:
        return CodeInspection(
            language="unknown",
            valid=True,
            facts=["No fenced code block was supplied; analysis is based on the question text."],
        )

    language, code = blocks[0]
    language = (language or "unknown").lower()
    if language not in {"python", "py"}:
        return CodeInspection(
            language=language,
            valid=True,
            facts=[f"A {language} code block with {len(code.splitlines())} lines was supplied."],
        )

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return CodeInspection(
            language="python",
            valid=False,
            facts=[],
            error=f"Python syntax error on line {exc.lineno}: {exc.msg}",
        )

    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
    functions = [node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]
    imports = [node for node in ast.walk(tree) if isinstance(node, (ast.Import, ast.ImportFrom))]
    dangerous = []
    for node in calls:
        name = ""
        if isinstance(node.func, ast.Name):
            name = node.func.id
        elif isinstance(node.func, ast.Attribute):
            name = node.func.attr
        if name in {"eval", "exec", "system", "popen"}:
            dangerous.append(name)

    facts = [
        f"Python syntax is valid; parsed {len(code.splitlines())} lines.",
        f"Found {len(functions)} function definition(s), {len(imports)} import(s), and {len(calls)} call(s).",
    ]
    if dangerous:
        facts.append("Potentially dangerous calls: " + ", ".join(sorted(set(dangerous))) + ".")
    return CodeInspection(language="python", valid=True, facts=facts)

