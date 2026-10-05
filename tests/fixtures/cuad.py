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
def split_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "make_cuad_split", ROOT / "scripts" / "make_cuad_split.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_manifest() -> dict[str, Any]:
    manifest: dict[str, Any] = json.loads(MANIFEST.read_text())
    return manifest
