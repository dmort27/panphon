"""Enforce the project's conventions (AGENTS.md) for library code: every
function is fully type-annotated, and every public function has a docstring
that documents each of its parameters."""

import ast
import pathlib
import unittest
from typing import NamedTuple

PACKAGE = pathlib.Path(__file__).resolve().parent.parent
FunctionNode = ast.FunctionDef | ast.AsyncFunctionDef


class Function(NamedTuple):
    where: str
    node: FunctionNode
    nested: bool


def _library_functions() -> list[Function]:
    funcs = []
    for path in sorted(PACKAGE.rglob('*.py')):
        if 'test' in path.relative_to(PACKAGE).parts:
            continue
        tree = ast.parse(path.read_text(encoding='utf-8'))
        scopes: list[ast.Module | ast.ClassDef] = [tree, *(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef))]
        top_level = {id(n) for scope in scopes for n in scope.body}
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                where = f'{path.relative_to(PACKAGE)}:{node.lineno} {node.name}'
                funcs.append(Function(where, node, id(node) not in top_level))
    return funcs


def _params(node: FunctionNode) -> list[ast.arg]:
    args = node.args
    params = args.posonlyargs + args.args + args.kwonlyargs
    params += [a for a in (args.vararg, args.kwarg) if a is not None]
    return [a for a in params if a.arg not in ('self', 'cls')]


class TestCodeConventions(unittest.TestCase):
    maxDiff = None

    def test_functions_are_fully_annotated(self) -> None:
        problems = []
        for where, node, _ in _library_functions():
            missing = [a.arg for a in _params(node) if a.annotation is None]
            if missing:
                problems.append(f'{where}: unannotated parameters {missing}')
            if node.returns is None and node.name != '__init__':
                problems.append(f'{where}: no return annotation')
        self.assertEqual(problems, [])

    def test_public_functions_document_their_parameters(self) -> None:
        problems = []
        for where, node, nested in _library_functions():
            if nested or node.name.startswith('_'):
                continue
            doc = ast.get_docstring(node)
            if doc is None:
                problems.append(f'{where}: no docstring')
                continue
            undocumented = [a.arg for a in _params(node) if a.arg not in doc]
            if undocumented:
                problems.append(f'{where}: parameters not documented {undocumented}')
        self.assertEqual(problems, [])


if __name__ == '__main__':
    unittest.main()
