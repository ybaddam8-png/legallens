import functools
import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "data" / "splits" / "cuad_split.json"
HAS_CUAD = (ROOT / "data" / "cuad").is_dir()


@functools.cache
def load_script(name: str) -> ModuleType:
    """Import scripts/<name>.py by path (scripts is not a package)."""
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def split_script() -> ModuleType:
    return load_script("make_cuad_split")


def load_manifest() -> dict[str, Any]:
    manifest: dict[str, Any] = json.loads(MANIFEST.read_text())
    return manifest
