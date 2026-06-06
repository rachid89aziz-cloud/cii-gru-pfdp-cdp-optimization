"""
Compatibility wrapper expected by Task 4 loader.
This file attempts to locate the actual Task2 light solver (existing elsewhere)
and expose `functional_interface` and `DEFAULT_PARAMS` at module level so the
Task 4 loader can load it by path.

It also provides a small smoke test when run directly.
"""
from pathlib import Path
import importlib.util
import sys
import os


def _find_and_load_candidate(candidate_paths):
    """Try each candidate path (string) using os.path.exists to avoid Path recursion."""
    for pstr in candidate_paths:
        if os.path.exists(pstr):
            spec = importlib.util.spec_from_file_location("task2_light_impl", pstr)
            if spec is None or spec.loader is None:
                continue
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    return None


THIS_FILE = os.path.abspath(__file__)
THIS_DIR = os.path.dirname(THIS_FILE)
PARENT_DIR = os.path.dirname(THIS_DIR)

# Candidate file paths as plain strings
candidates = [
    os.path.join(THIS_DIR, "Task2-Functional Interface light.py"),
    os.path.join(THIS_DIR, "Task2-Functional Interfacelight.py"),
    os.path.join(PARENT_DIR, "Task2-Functional Interface light.py"),
    os.path.join(PARENT_DIR, "Task2-Functional Interface.py"),
    os.path.join(PARENT_DIR, "Task2-Functional Interfacelight.py"),
]

# remove this wrapper file from candidates to avoid recursively loading ourselves
candidates = [p for p in candidates if os.path.abspath(p) != THIS_FILE]

_mod = _find_and_load_candidate(candidates)
if _mod is None:
    raise FileNotFoundError(f"Could not locate Task2 light solver in candidates: {candidates}")

# expose functional_interface and DEFAULT_PARAMS if present
if not hasattr(_mod, "functional_interface"):
    raise AttributeError("Located module does not provide functional_interface(...)")

functional_interface = _mod.functional_interface
DEFAULT_PARAMS = getattr(_mod, "DEFAULT_PARAMS", {})


if __name__ == "__main__":
    import numpy as _np
    rng = _np.random.default_rng(42)
    rp = rng.normal(loc=DEFAULT_PARAMS.get("S0", 0.04), scale=0.03, size=20)
    out = functional_interface(rp, {"plot": False, "verbose": False})
    print(out["utility"])
