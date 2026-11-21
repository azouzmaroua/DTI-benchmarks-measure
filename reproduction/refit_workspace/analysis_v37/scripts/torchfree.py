"""Make pharmunit.data importable without torch.

pharmunit.data needs only the pandas loaders in pharmunit/dataset.py, but that module imports torch at
the top. On a machine with little free memory the torch import alone can fail. This shim compiles the
three loader functions verbatim from pharmunit/dataset.py (no copy of their logic) into a stand-in
module registered as pharmunit.dataset, so prepare_splits runs exactly the same code without torch.

Import this module before pharmunit.data.
"""
import ast
import sys
import types
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import pharmunit  # noqa: E402,F401  (package __init__ has no torch import)

_SRC = ROOT / "pharmunit" / "dataset.py"
_WANTED = ("load_pair_csv", "load_pair_txt", "load_pairs")
_tree = ast.parse(_SRC.read_text(encoding="utf-8"))
_nodes = [n for n in _tree.body if isinstance(n, ast.FunctionDef) and n.name in _WANTED]
assert sorted(n.name for n in _nodes) == sorted(_WANTED), "loader functions not found in dataset.py"
_mod = types.ModuleType("pharmunit.dataset")
_mod.__dict__.update({"pd": pd, "Path": Path, "__annotations__": {}})
exec(compile(ast.Module(body=_nodes, type_ignores=[]), str(_SRC), "exec"), _mod.__dict__)
sys.modules["pharmunit.dataset"] = _mod
pharmunit.dataset = _mod
