"""
I/O helpers for Task 4: saving pickle/json and managing the outputs directory.
"""
from pathlib import Path
import pickle
import json


def create_output_dir(project_root: Path) -> Path:
    project_root = Path(project_root)
    out = project_root.parent / "outputs"
    out.mkdir(parents=True, exist_ok=True)
    return out


def save_pkl(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
