"""Refuse changed private scheduler semantics until the adapter is reviewed."""

import ast
import hashlib
import inspect
import json
import textwrap
from pathlib import Path


def fingerprint(source):
    tree = ast.parse(textwrap.dedent(source))
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                node.body = node.body[1:]
    canonical = ast.dump(tree, include_attributes=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


def verify_runtime(scheduler_cls):
    expected = json.loads(Path(__file__).with_name("verified_api.json").read_text())
    mismatches = []
    for name, digest in expected["scheduler_methods"].items():
        method = getattr(scheduler_cls, name, None)
        if method is None or fingerprint(inspect.getsource(method)) != digest:
            mismatches.append(name)
    if mismatches:
        raise RuntimeError(
            "PD barrier private Scheduler API differs from verified RC2 source: "
            + ", ".join(mismatches)
            + "; provide your source for adaptation; do not bypass this check"
        )
