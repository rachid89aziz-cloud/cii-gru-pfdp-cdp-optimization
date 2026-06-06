"""
Load a DP solver module from a file path and return the `functional_interface` callable.
"""
from pathlib import Path
import importlib.util


def load_dp_solver_from_file(dp_solver_path: Path):
    dp_solver_path = Path(dp_solver_path)
    if not dp_solver_path.exists():
        raise FileNotFoundError(f"DP solver file not found: {dp_solver_path}")

    spec = importlib.util.spec_from_file_location("dp_solver_module", str(dp_solver_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module spec from: {dp_solver_path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    if not hasattr(module, "functional_interface"):
        raise AttributeError("Loaded DP module does not define functional_interface(...)")

    return module.functional_interface
