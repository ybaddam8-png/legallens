"""Cut named sections out of a `pdftotext -raw` dump of an Indian Central Act PDF.

Writes the @@-format file read by regs_txt_to_jsonl.py and prints a review report.
Excluded: Illustrations, State amendments, footnotes, watermark, amendment markers.
"""
import argparse
import re
from pathlib import Path
from typing import NamedTuple

HEAD_RE = re.compile(r"^\[?(\d+[A-Z]?)\.\s*(.+?)—")
STOP_RE = re.compile(r"^(Illustrations?$|STATE AMENDMENTS?\b)")
HEAD_FOOT_RE = re.compile(r"^\d{1,2}\. (Subs|Ins|Omitted|Rep|Added|Re-?numbered|The words)\b")
NOTE_RE = re.compile(r"^[1-9]\.\s+[A-Z‘“\"']")
WATER_RE = re.compile(r"^[A-Za-z](?:\s+[A-Za-z]){2,}$")
JUNK_RE = re.compile(r"^(\d{1,3}|\*[\s*.]*)$")
MARK_RE = re.compile(r"(?<=[\s—])\d{1,2}\s?\[")
STAR_RE = re.compile(r"\*+(?:\s*\*+)*\.?")
REF_RE = re.compile(r"(?<=[A-Za-z,;])\d{1,2}(?=\s|[;,.)]|$)")
END_REF_RE = re.compile(r"(?<=\.)\d{1,2}$")
SPACE_RE = re.compile(r"(?<=[A-Za-z0-9)”])\s+(?=[;,.])")
DOT_REF_RE = re.compile(r"(?<=[a-z]{3}\.)\d{1,2}(?= [A-Z])")
SUSPECT_RE = re.compile(r"(Subs|Ins|Rep)\. by|I n d|STATE AMENDMENT")
END_CHARS = (".", ")", "”")
MAX_FOOT = 12


class Section(NamedTuple):
    num: str
    heading: str
    body: str
    dropped: list[str]
    found: list[str]


def find_heads(lines: list[str]) -> list[tuple[int, str]]:
    heads = []
    for i, ln in enumerate(lines):
        m = HEAD_RE.match(ln)
        if m and not HEAD_FOOT_RE.match(ln):
            heads.append((i, m.group(1)))
    return heads


def collect(rows: list[str], num: str) -> tuple[list[str], list[str]]:
    body: list[str] = []
    dropped: list[str] = []
    run = 0
    cont = False
    for ln in rows:
        if STOP_RE.match(ln):
            break
        if WATER_RE.match(ln) or JUNK_RE.match(ln):
            dropped.append(ln)
            cont, run = False, 0
        elif NOTE_RE.match(ln) or HEAD_FOOT_RE.match(ln) or cont:
            dropped.append(ln)
            run = run + 1 if cont else 1
            if run > MAX_FOOT:
                raise SystemExit(f"section {num}: footnote block too long")
            cont = not ln.endswith(END_CHARS)
        else:
            body.append(ln)
    return body, dropped


def cut(lines: list[str], heads: list[tuple[int, str]], num: str) -> tuple[list[str], list[str]]:
    starts = [pos for pos, n in heads if n == num]
    if len(starts) != 1:
        raise SystemExit(f"section {num}: {len(starts)} heading lines found, need exactly 1")
    first = starts[0]
    later = [pos for pos, _ in heads if pos > first]
    end = later[0] if later else len(lines)
    body, dropped = collect([ln.strip() for ln in lines[first + 1 : end]], num)
    return [lines[first].strip(), *body], dropped


def clean(block: list[str]) -> tuple[str, list[str]]:
    text = " ".join(block)
    text = MARK_RE.sub("", text)
    text = STAR_RE.sub(" ", text)
    text = text.replace("[", "").replace("]", "")
    found: list[str] = []
    for rx in (REF_RE, DOT_REF_RE):
        found += [text[max(0, m.start() - 14) : m.end() + 6] for m in rx.finditer(text)]
        text = rx.sub("", text)
    text = " ".join(text.split())
    if END_REF_RE.search(text):
        found.append(text[-20:])
        text = END_REF_RE.sub("", text)
    return SPACE_RE.sub("", text), found


def split_heading(num: str, text: str) -> tuple[str, str]:
    head, sep, body = text.partition("—")
    if not sep or not body.strip():
        raise SystemExit(f"section {num}: no heading/body split on an em dash")
    heading = re.sub(r"^\d+[A-Z]?\.\s*", "", head).strip()
    return heading, body.strip()


def report(sec: Section, full: bool) -> None:
    body = sec.body
    print(f"--- s.{sec.num} | {sec.heading} | {len(body.split())} words")
    print(body if full else f"{body[:70]} ... {body[-70:]}")
    for d in sec.dropped:
        print(f"    dropped: {d!r}")
    for f in sec.found:
        print(f"    ref removed: {f!r}")
    if SUSPECT_RE.search(body):
        print("    WARNING: footnote-like text left in body, read this one against the PDF")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("raw")
    ap.add_argument("out")
    ap.add_argument("--act", required=True)
    ap.add_argument("--date", required=True)
    ap.add_argument("--in-force-from", required=True)
    ap.add_argument("--full", default="", help="comma-separated sections to print in full")
    ap.add_argument("sections", nargs="+")
    args = ap.parse_args()
    lines = Path(args.raw).read_text(encoding="utf-8").splitlines()
    heads = find_heads(lines)
    full = set(args.full.split(","))
    out = [f"@@act: {args.act}", f"@@date: {args.date}", f"@@in_force_from: {args.in_force_from}"]
    for num in args.sections:
        block, dropped = cut(lines, heads, num)
        text, found = clean(block)
        heading, body = split_heading(num, text)
        out += [f"@@section: {num}", f"@@heading: {heading}", body]
        report(Section(num, heading, body, dropped, found), num in full)
    Path(args.out).write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"\nwrote {len(args.sections)} sections to {args.out}")


if __name__ == "__main__":
    main()
