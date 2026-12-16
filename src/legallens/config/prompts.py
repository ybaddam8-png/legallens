import hashlib
from pathlib import Path
from typing import NamedTuple

from legallens.config.settings import ROOT

PROMPTS_DIR = ROOT / "configs" / "prompts"


class Prompt(NamedTuple):
    name: str
    text: str
    sha256: str


def load_prompt(name: str, directory: Path = PROMPTS_DIR) -> Prompt:
    """configs/prompts/<name>.txt and the sha256 of its bytes. Versions are separate files."""
    data = (directory / f"{name}.txt").read_bytes()
    return Prompt(name, data.decode(), hashlib.sha256(data).hexdigest())
