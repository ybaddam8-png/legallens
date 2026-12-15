"""Fake pdftotext-style dumps for extractor tests. Lorem text only, no real statute text."""

FF = "\x0c"

# En-dash Act layout: ref digit on its own line before a head, split head, wrapped title,
# CHAPTER lines, page footnotes, watermark with a page number after a form feed.
EN_DASH_ACT = f"""LIST OF AMENDING ACTS
1. The Fake Act, 2001 (1 of 2001).
2
[10A. Lorem heading one.–Lorem body one two
three four.]
CHAPTER IV
FAKE CHAPTER TITLE
11. Second heading.–Second body with note 1
[bracketed] text.
1. Ins. by Act 1 of 2001, s. 2 (w.e.f. 01-01-2001).
I n d i a C
o d e{FF}14
more second body.
4
[12A. 5
[Split] heading here.–Split body one
two.]
13. Wrapped title text 2
[inside brackets] continues.–Wrapped body.
14. Last heading.–Last body.
15. Warn heading.–Body Subs. by lorem word3, end.
"""

# Rule-number layout: em-dash and hyphen heads, running headers, press code, a trailer after
# the stop line and a second rule set that repeats rule 3.
RULES = """NOTIFICATION
1. Short title and commencement — (1) Lorem first.
3. Fake rule three.— Rule three body line
THE GAZETTE OF FAKE : EXTRA
more rule three.
4. Fake rule four.-Rule four body hyphen
1330 GI/11-2A
[ II- junk 3(i)]
tail four.
[F. No. 1(2)/2000-X]
SIGNED PERSON
3. Fake rule three.— Other set body
"""
RULES_DASH = r"(?<=\.)\s*[—-]"
RULES_DROP = r"^(THE GAZETTE OF|\[[^\]]*3\(i\)\]|1330 GI/)"
RULES_STOP = r"^\[F\. No\."

# Default (em dash) layout, the Contract Act shape: Illustrations and State amendments stop.
EM_DASH_ACT = f"""10. Fake heading ten.—Alpha beta1 gamma.
Illustrations
(a) ignored illustration.
11. Fake heading eleven.—1[Delta epsilon] zeta.
1. Subs. by Act 1 of 1900, s. 2, for “x”.
I n d i a C
o d e{FF}9
12. Fake twelve.—Eta theta.
STATE AMENDMENT
Ignored state text.
"""
