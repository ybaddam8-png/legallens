"""Convert a hand-pasted statute text file into a data/regs/*.jsonl file.

Input (UTF-8). Header lines before the first @@section apply to the whole file:
  @@act: <act name>
  @@date: YYYY-MM-DD             (date you copied the text)
  @@in_force_from: YYYY-MM-DD    (default for all sections)
Then, per section:
  @@section: 27
  @@heading: <heading>
  @@in_force_from: YYYY-MM-DD    (optional per-section override)
  <text lines until the next @@section>
"""
import json
import sys
from pathlib import Path


def parse(lines: list[str]) -> tuple[dict[str, str], list[dict[str, object]]]:
    head: dict[str, str] = {}
    sections: list[dict[str, object]] = []
    cur: dict[str, object] | None = None
    for raw in lines:
        line = raw.rstrip("\n")
        if line.startswith("@@"):
            key, _, val = line[2:].partition(":")
            key, val = key.strip(), val.strip()
            if key == "section":
                cur = {"section": val, "heading": "", "text": []}
                sections.append(cur)
            elif cur is None:
                head[key] = val
            else:
                cur[key] = val
        elif cur is not None:
            text = cur["text"]
            assert isinstance(text, list)
            text.append(line)
    return head, sections


def to_records(head: dict[str, str], sections: list[dict[str, object]]) -> list[dict[str, str]]:
    records = []
    for sec in sections:
        text_lines = sec["text"]
        assert isinstance(text_lines, list)
        text = " ".join(" ".join(text_lines).split())
        in_force = str(sec.get("in_force_from") or head.get("in_force_from") or "")
        rec = {
            "act": head.get("act", ""),
            "section": str(sec["section"]),
            "heading": str(sec["heading"]),
            "date": head.get("date", ""),
            "in_force_from": in_force,
            "text": text,
        }
        missing = [k for k in ("act", "section", "date", "in_force_from", "text") if not rec[k]]
        if missing:
            raise SystemExit(f"section {rec['section']!r}: missing {missing}")
        records.append(rec)
    return records


def main() -> None:
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    head, sections = parse(src.read_text(encoding="utf-8").splitlines())
    records = to_records(head, sections)
    body = "\n".join(json.dumps(r, ensure_ascii=False) for r in records)
    dst.write_text(body + "\n", encoding="utf-8")
    print(f"wrote {len(records)} sections to {dst}")


if __name__ == "__main__":
    main()
