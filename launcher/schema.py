# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Static discovery of runnable policies and their CLI flags.

``policies/<name>/run.py`` launches Isaac Sim at import time, so the flags are
read from the source with :mod:`ast` instead of importing the module. The
shared eval flags come from ``add_common_eval_args`` in ``robolab/eval/runner.py``.
"""

from __future__ import annotations

import ast
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent.parent
POLICIES_DIR = REPO_DIR / "policies"
RUNNER_PY = REPO_DIR / "robolab" / "eval" / "runner.py"
TASK_METADATA = REPO_DIR / "robolab" / "tasks" / "_metadata" / "task_metadata.json"

# Flags the launcher controls itself (or that make no sense from a form).
_HIDDEN = {"--help"}

# Subset of IsaacLab AppLauncher flags worth exposing; the rest go in "extra args".
# GPU choice is done with CUDA_VISIBLE_DEVICES, not --device: with Isaac Sim 5.1,
# --device cuda:1 stalls at "Starting the simulation" (usdrt: "GPUs other than
# cuda:0 are not currently supported").
APP_ARGS = [
    {"flag": "--headless", "dest": "headless", "kind": "bool", "default": True,
     "help": "Run without the Isaac Sim GUI window."},
]


@dataclass
class Arg:
    flag: str                      # canonical long flag, e.g. --remote-host
    dest: str
    kind: str                      # str | int | float | bool | choice | list
    default: object = None
    help: str = ""
    choices: list | None = None
    negate: bool = False           # store_false
    group: str = "policy"


@dataclass
class Policy:
    name: str
    script: str                    # relative to repo
    doc: str = ""
    args: list[Arg] = field(default_factory=list)


_UNRESOLVED = object()


def _eval(node: ast.AST, env: dict):
    """literal_eval plus module-level names and ``[*NAME, ...]`` splats."""
    if isinstance(node, ast.Name):
        return env.get(node.id, _UNRESOLVED)
    if isinstance(node, (ast.List, ast.Tuple)):
        out = []
        for elt in node.elts:
            if isinstance(elt, ast.Starred):
                inner = _eval(elt.value, env)
                if not isinstance(inner, (list, tuple)):
                    return _UNRESOLVED
                out.extend(inner)
            else:
                v = _eval(elt, env)
                if v is _UNRESOLVED:
                    return _UNRESOLVED
                out.append(v)
        return out
    try:
        return ast.literal_eval(node)
    except Exception:
        return _UNRESOLVED


def _literal_env(tree: ast.Module) -> dict:
    env: dict = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            v = _eval(node.value, env)
            if v is not _UNRESOLVED:
                env[node.targets[0].id] = v
    return env


def _value(node: ast.AST, env: dict):
    if isinstance(node, ast.Name) and node.id not in env:
        return {"int": int, "float": float, "str": str}.get(node.id, node.id)
    if isinstance(node, ast.Attribute):
        return node.attr
    v = _eval(node, env)
    return None if v is _UNRESOLVED else v


def _args_from_calls(nodes, env: dict, group: str) -> list[Arg]:
    out: list[Arg] = []
    for node in nodes:
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "add_argument"):
            continue
        flags = [a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
        if not flags or not flags[0].startswith("--") or flags[0] in _HIDDEN:
            continue
        kw = {k.arg: _value(k.value, env) for k in node.keywords if k.arg}
        flag = flags[0]
        dest = kw.get("dest") or flag.lstrip("-").replace("-", "_")
        action = kw.get("action")
        typ = kw.get("type")
        help_ = kw.get("help") or ""
        if isinstance(help_, str):
            help_ = help_.replace("%%", "%")
        if action in ("store_true", "store_false"):
            negate = action == "store_false"
            default = kw.get("default", negate)
            # A store_true flag whose default is already True cannot change anything.
            if not negate and default is True:
                continue
            arg = Arg(flag, dest, "bool", default=False, help=help_, negate=negate, group=group)
        elif isinstance(kw.get("choices"), (list, tuple)) and kw["choices"]:
            arg = Arg(flag, dest, "choice", default=kw.get("default"), help=help_,
                      choices=list(kw["choices"]), group=group)
        elif kw.get("nargs") in ("+", "*"):
            arg = Arg(flag, dest, "list", default=kw.get("default"), help=help_, group=group)
        else:
            kind = {int: "int", float: "float"}.get(typ, "float" if typ == "_unit_interval" else "str")
            arg = Arg(flag, dest, kind, default=kw.get("default"), help=help_, group=group)
        out.append(arg)
    return out


def common_args() -> list[Arg]:
    tree = ast.parse(RUNNER_PY.read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "add_common_eval_args")
    env = _literal_env(tree)
    env["DEFAULT_TASK_SUBFOLDERS"] = ["benchmark"]
    return _args_from_calls(ast.walk(fn), env, "common")


def discover_policies() -> dict[str, Policy]:
    policies: dict[str, Policy] = {}
    for run_py in sorted(POLICIES_DIR.glob("*/run.py")):
        tree = ast.parse(run_py.read_text())
        env = _literal_env(tree)
        # Only module-level add_argument calls belong to the CLI.
        calls = [n.value for n in tree.body if isinstance(n, ast.Expr)]
        args = _args_from_calls(calls, env, "policy")
        policies[run_py.parent.name] = Policy(
            name=run_py.parent.name,
            script=str(run_py.relative_to(REPO_DIR)),
            doc=(ast.get_docstring(tree) or "").strip().splitlines()[0] if ast.get_docstring(tree) else "",
            args=args,
        )
    return policies


def load_tasks() -> list[dict]:
    try:
        meta = json.loads(TASK_METADATA.read_text())
    except (OSError, json.JSONDecodeError):
        return []
    tasks = []
    for t in meta:
        attrs = [a.strip() for a in str(t.get("attributes") or "").split(",") if a.strip()]
        tasks.append({
            "name": t["task_name"],
            "instruction": t.get("instruction", ""),
            "attributes": attrs,
            "scene": t.get("scene", ""),
            "episode_s": t.get("episode_s"),
            "difficulty": t.get("difficulty_label", ""),
            "folder": str(t.get("filename", "")).split("/")[0],
        })
    return tasks


def isaac_extras() -> list[str]:
    import tomllib

    data = tomllib.loads((REPO_DIR / "pyproject.toml").read_text())
    return [k for k in data.get("project", {}).get("optional-dependencies", {}) if k.startswith("isaac")]


def full_schema() -> dict:
    return {
        "policies": {k: asdict(v) for k, v in discover_policies().items()},
        "common": [asdict(a) for a in common_args()],
        "app": APP_ARGS,
        "extras": isaac_extras(),
        "tasks": load_tasks(),
    }
