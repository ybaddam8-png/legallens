"""Download the NLI verifier at a pinned revision into models/ and pin it in models.lock.yaml.

The only network step of the verifier work. Prints file names, sizes and the revision only.
"""

import sys
from pathlib import Path

import yaml
from huggingface_hub import HfApi, snapshot_download

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "configs" / "models.lock.yaml"
NAME = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
DEST = ROOT / "models" / "deberta-v3-base-mnli-fever-anli"
SMALL = ("*.json", "*.model", "*.txt", "*.md")


def pick_weights(files: list[str]) -> str:
    """Safetensors when the repo has them, else the PyTorch .bin."""
    for pattern in (".safetensors", ".bin"):
        found = [f for f in files if f.endswith(pattern)]
        if found:
            return f"*{pattern}"
    raise SystemExit("STOP: repo holds neither .safetensors nor .bin weights")


def pin(revision: str) -> None:
    text = LOCK.read_text()
    head = "".join(ln for ln in text.splitlines(keepends=True) if ln.startswith("#"))
    models = yaml.safe_load(text)["models"]
    models[NAME] = revision
    LOCK.write_text(head + yaml.safe_dump({"models": models}, sort_keys=True))


def main() -> int:
    info = HfApi().model_info(NAME)
    revision = str(info.sha)
    files = [s.rfilename for s in info.siblings or []]
    print(f"revision {revision}; files {sorted(files)}")
    snapshot_download(
        NAME, revision=revision, local_dir=DEST, allow_patterns=[*SMALL, pick_weights(files)]
    )
    pin(revision)
    for p in sorted(DEST.glob("*")):
        if p.is_file():
            print(f"{p.name} {p.stat().st_size}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
