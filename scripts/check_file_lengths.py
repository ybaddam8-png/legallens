import pathlib
import sys

LIMIT = 300
bad = [
    (str(p), n)
    for p in pathlib.Path("src").rglob("*.py")
    if (n := len(p.read_text().splitlines())) > LIMIT
]
for path, n in bad:
    print(f"{path}: {n} lines (limit {LIMIT})")
sys.exit(1 if bad else 0)
