"""Load the repo's conversion code by file path.

Importing ``rlinf...`` would run the vendored runtime's package init (ray, hydra, ...). Loading
the single file by path only needs torch. Used by the T1 reference-table generator and later by
twin/actions.py (T2), so twin and Ctrl-World share the exact same conversion functions.

WP 6.1 adds the policy side: ``load_pose_utils`` (the Cosmos policy's pose maths, by file path)
and ``load_policy_window_methods``, three methods of ``UR5EEFLeRobotDataset`` that build the
policy's 10-D training actions from a recorded episode. That dataset module cannot be imported
here (it needs the ``lerobot`` package, which the twin does not install), so the three methods
are compiled from the vendored file's own source with ``ast``; nothing is copied or rewritten,
and tracebacks point at the vendored file's line numbers.
"""

from __future__ import annotations
import __future__

import ast
import functools
import hashlib
import importlib.util
import sys
import typing
from pathlib import Path
from types import ModuleType, SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[2]
EEF_POSE_ADAPTER_PATH = (
    REPO_ROOT
    / "third_party"
    / "rlinf_runtime"
    / "rlinf"
    / "envs"
    / "world_model"
    / "eef_pose_adapter.py"
)
_COSMOS_ACTION = REPO_ROOT / "third_party" / "cosmos_framework" / "data" / "vfm" / "action"
POSE_UTILS_PATH = _COSMOS_ACTION / "pose_utils.py"
POLICY_DATASET_PATH = _COSMOS_ACTION / "datasets" / "ur5_eef_lerobot_dataset.py"
POLICY_DATASET_CLASS = "UR5EEFLeRobotDataset"
POLICY_WINDOW_METHODS = ("_build_index", "_select_observation_rows", "_build_relative_eef_action")
_MODULE_NAME = "_twin_repo_eef_pose_adapter"
_POSE_UTILS_NAME = "_twin_repo_pose_utils"


def _load_by_path(name: str, path: Path) -> ModuleType:
    if not path.is_file():
        raise FileNotFoundError(f"repo file not found at {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    # Must be registered before exec: @dataclass with `from __future__ import annotations`
    # looks the module up in sys.modules.
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


@functools.cache
def load_eef_pose_adapter() -> ModuleType:
    """Return the repo's ``eef_pose_adapter`` module (requires torch)."""
    return _load_by_path(_MODULE_NAME, EEF_POSE_ADAPTER_PATH)


@functools.cache
def load_pose_utils() -> ModuleType:
    """Return the Cosmos policy's ``pose_utils`` module (requires torch and scipy)."""
    return _load_by_path(_POSE_UTILS_NAME, POSE_UTILS_PATH)


@functools.cache
def load_policy_window_methods() -> SimpleNamespace:
    """The policy dataset's window construction, compiled from the vendored source.

    Returns ``build_index``, ``select_observation_rows`` and ``build_relative_eef_action``: the
    unbound methods ``UR5EEFLeRobotDataset._build_index``, ``._select_observation_rows`` and
    ``._build_relative_eef_action`` (``ur5_eef_lerobot_dataset.py:201-210, 255-265, 314-332``),
    plus ``source_sha256`` of the file. Call them with an object that has the attributes the
    methods read (``twin.demo_check`` builds it from a recorded episode). The module-level names
    they use (``_STATE_FEATURE``, ``_ACTION_FEATURE``, ``np``, ``torch``, and pose_utils'
    ``build_abs_pose_from_components``, ``pose_abs_to_rel``) are supplied by name.
    """
    import numpy as np
    import torch

    source = POLICY_DATASET_PATH.read_text()
    tree = ast.parse(source, filename=str(POLICY_DATASET_PATH))
    constants = [
        node
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(getattr(t, "id", "") in ("_STATE_FEATURE", "_ACTION_FEATURE") for t in node.targets)
    ]
    cls = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == POLICY_DATASET_CLASS
    )
    methods = {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}
    missing = [m for m in POLICY_WINDOW_METHODS if m not in methods]
    if len(constants) != 2 or missing:
        raise RuntimeError(f"{POLICY_DATASET_PATH}: expected names not found ({missing})")

    module = ast.Module(
        body=[*constants, *(methods[m] for m in POLICY_WINDOW_METHODS)], type_ignores=[]
    )
    code = compile(
        module,
        str(POLICY_DATASET_PATH),
        "exec",
        flags=__future__.annotations.compiler_flag,
        dont_inherit=True,
    )
    pu = load_pose_utils()
    namespace = {
        "np": np,
        "torch": torch,
        "Any": typing.Any,
        "build_abs_pose_from_components": pu.build_abs_pose_from_components,
        "pose_abs_to_rel": pu.pose_abs_to_rel,
    }
    exec(code, namespace)  # noqa: S102 - the vendored file's own methods, see the docstring
    return SimpleNamespace(
        build_index=namespace["_build_index"],
        select_observation_rows=namespace["_select_observation_rows"],
        build_relative_eef_action=namespace["_build_relative_eef_action"],
        state_feature=namespace["_STATE_FEATURE"],
        action_feature=namespace["_ACTION_FEATURE"],
        source_sha256=hashlib.sha256(source.encode()).hexdigest(),
    )
