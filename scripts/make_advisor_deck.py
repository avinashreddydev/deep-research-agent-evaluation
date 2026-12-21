"""Build reports/why_rewrite_corpus.pdf, a slide deck explaining why the corpus
needs rewriting for search.

Usage: uv run --with reportlab python scripts/make_advisor_deck.py

All figures come from reports/dataset_quality.md and the token counts in
data/stats/. Excerpts are from the public plain-text corpora.
"""

import os
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph

OUT = Path("reports/why_rewrite_corpus.pdf")
W, H = 960, 540  # 16:9
M = 56  # side margin

INK = HexColor("#1B2430")
MUTED = HexColor("#5F6B7A")
RULE = HexColor("#D5DBE3")
PANEL = HexColor("#F2F5F9")
BLUE = HexColor("#2459B8")
BLUE_LIGHT = HexColor("#C9D8F2")
ORANGE = HexColor("#C2571A")
ORANGE_LIGHT = HexColor("#FBE9DC")
GREEN = HexColor("#1F7A4D")
GREEN_LIGHT = HexColor("#DDF1E6")
WHITE = HexColor("#FFFFFF")

REG, BOLD, MONO = "Helvetica", "Helvetica-Bold", "Courier"
for folder in ("/usr/share/fonts/truetype/liberation", "/usr/share/fonts/truetype/liberation2"):
    regular = os.path.join(folder, "LiberationSans-Regular.ttf")
    if os.path.exists(regular):
        pdfmetrics.registerFont(TTFont("Body", regular))
        pdfmetrics.registerFont(TTFont("Body-Bold", os.path.join(folder, "LiberationSans-Bold.ttf")))
        pdfmetrics.registerFont(TTFont("Mono", os.path.join(folder, "LiberationMono-Regular.ttf")))
        pdfmetrics.registerFontFamily("Body", normal="Body", bold="Body-Bold")
        REG, BOLD, MONO = "Body", "Body-Bold", "Mono"
        break


def style(size=16, color=INK, font=None, leading=None, **kw):
    return ParagraphStyle(
        "s", fontName=font or REG, fontSize=size, leading=leading or size * 1.36,
        textColor=color, alignment=TA_LEFT, **kw,
    )


c = canvas.Canvas(str(OUT), pagesize=(W, H))
c.setTitle("Why the corpus needs rewriting for search")
c.setAuthor("deepresearch-datasets")
page_no = 0


def text(content, x, top, width, st):
    """Draw wrapped text with its top edge at `top`; return the y below it."""
    p = Paragraph(content, st)
    _, h = p.wrap(width, H)
    p.drawOn(c, x, top - h)
    return top - h


def panel(x, top, width, height, fill=PANEL, stroke=None, radius=8):
    c.setFillColor(fill)
    c.setStrokeColor(stroke or fill)
    c.setLineWidth(1)
    c.roundRect(x, top - height, width, height, radius, fill=1, stroke=1 if stroke else 0)


def slide(title, kicker=None):
    """Start a slide; return the y where content begins."""
    global page_no
    if page_no:
        c.showPage()
    page_no += 1
    c.setFillColor(WHITE)
    c.rect(0, 0, W, H, fill=1, stroke=0)
    y = H - 44
    if kicker:
        c.setFont(BOLD, 11)
        c.setFillColor(BLUE)
        c.drawString(M, y, kicker.upper())
        y -= 12
    y = text(title, M, y, W - 2 * M, style(27, font=BOLD, leading=33))
    c.setStrokeColor(RULE)
    c.setLineWidth(1)
    c.line(M, y - 14, W - M, y - 14)
    c.setFont(REG, 10)
    c.setFillColor(MUTED)
    c.drawRightString(W - M, 24, str(page_no))
    c.drawString(M, 24, "Corpus rewriting for search")
    return y - 34


def bullets(items, x, top, width, size=16, gap=10, color=INK):
    y = top
    for item in items:
        c.setFillColor(BLUE)
        c.circle(x + 4, y - size * 0.62, 2.6, fill=1, stroke=0)
        y = text(item, x + 18, y, width - 18, style(size, color)) - gap
    return y


def stat(x, top, width, number, label, color=BLUE, height=104):
    panel(x, top, width, height)
    c.setFont(BOLD, 34)
    c.setFillColor(color)
    c.drawString(x + 16, top - 46, number)
    text(label, x + 16, top - 56, width - 32, style(12.5, MUTED, leading=16))


def hbar(x, top, width, label, value, share, color=BLUE, label_w=250, row=34):
    """One labelled horizontal bar; `share` is 0..1 of the track."""
    text(label, x, top - 6, label_w - 12, style(13.5, leading=17))
    track_x, track_w = x + label_w, width - label_w - 96
    c.setFillColor(PANEL)
    c.rect(track_x, top - 24, track_w, 16, fill=1, stroke=0)
    c.setFillColor(color)
    c.rect(track_x, top - 24, max(track_w * share, 2), 16, fill=1, stroke=0)
    c.setFont(BOLD, 13.5)
    c.setFillColor(INK)
    c.drawString(track_x + track_w + 10, top - 21, value)
    return top - row


def quote(x, top, width, body, caption, color=ORANGE, fill=ORANGE_LIGHT, mono_size=12.5):
    """A verbatim document excerpt with its source underneath."""
    p = Paragraph(body, style(mono_size, INK, font=MONO, leading=mono_size * 1.4))
    _, h = p.wrap(width - 32, H)
    cap = Paragraph(caption, style(11, MUTED, leading=14))
    _, ch = cap.wrap(width - 32, H)
    height = h + ch + 30
    panel(x, top, width, height, fill=fill)
    c.setFillColor(color)
    c.rect(x, top - height, 4, height, fill=1, stroke=0)
    p.drawOn(c, x + 18, top - 12 - h)
    cap.drawOn(c, x + 18, top - 20 - h - ch)
    return top - height


# ---------------------------------------------------------------- 1. title
page_no += 1
c.setFillColor(INK)
c.rect(0, 0, W, H, fill=1, stroke=0)
c.setFillColor(BLUE)
c.rect(M, H - 150, 56, 5, fill=1, stroke=0)
text("Why the corpus needs rewriting before we can search it well", M, H - 170, 760,
     style(40, WHITE, font=BOLD, leading=47))
text("What we found in BrowseComp-Plus and SynthComp-En, what rewriting would fix, "
     "what it would not, and how we will test it.", M, H - 290, 700, style(18, HexColor("#C5CEDA"), leading=26))
c.setFont(REG, 12)
c.setFillColor(HexColor("#8F9BAB"))
c.drawString(M, 44, "Based on a full scan of both corpora: 100,195 documents and 25,303 chunks")

# ------------------------------------------------------------- 2. the setup
y = slide("The benchmarks ask hard questions that must be answered from a fixed set of documents",
          "Background")
y = text("An agent gets a question, searches a frozen collection of web pages, and has to find the "
         "right pages before it can answer. Nothing outside that collection is available.",
         M, y, W - 2 * M, style(16.5, leading=24)) - 22
col = (W - 2 * M - 24) / 2
for i, (name, rows) in enumerate((
    ("BrowseComp-Plus", [("100,195", "web documents"), ("830", "questions"),
                         ("6.1", "documents needed per question, on average")]),
    ("SynthComp-En", [("25,303", "text chunks (up to 1,200 characters each)"), ("395", "questions"),
                      ("3 to 9", "chunks needed per question")]),
)):
    x = M + i * (col + 24)
    panel(x, y, col, 178)
    c.setFont(BOLD, 17)
    c.setFillColor(INK)
    c.drawString(x + 18, y - 30, name)
    yy = y - 48
    for number, label in rows:
        c.setFont(BOLD, 20)
        c.setFillColor(BLUE)
        c.drawString(x + 18, yy - 22, number)
        text(label, x + 118, yy - 6, col - 136, style(13.5, MUTED, leading=17))
        yy -= 40
y -= 200
text("<b>Two labels matter.</b> An <b>evidence</b> document is one the question cannot be answered "
     "without. A <b>gold</b> document is an evidence document that also contains the final answer.",
     M, y, W - 2 * M, style(15, leading=22))

# ------------------------------------------- 3. multiple evidence is the norm
y = slide("Almost every question needs several documents, so one unfindable page breaks the answer",
          "Why document quality matters")
hist = {1: 3, 2: 27, 3: 79, 4: 122, 5: 133, 6: 118, 7: 102, 8: 101, 9: 86, 10: 42, 11: 12, 12: 4, 13: 1}
chart_x, chart_w, base, chart_h = M, 560, 96, 250
bar_w = chart_w / len(hist)
peak = max(hist.values())
c.setStrokeColor(RULE)
c.line(chart_x, base, chart_x + chart_w, base)
for i, (k, v) in enumerate(hist.items()):
    h = chart_h * v / peak
    x = chart_x + i * bar_w
    c.setFillColor(BLUE if k >= 2 else ORANGE)
    c.rect(x + 5, base, bar_w - 10, max(h, 1.5), fill=1, stroke=0)
    c.setFont(BOLD, 11)
    c.setFillColor(INK)
    c.drawCentredString(x + bar_w / 2, base + h + 5, str(v))
    c.setFont(REG, 11.5)
    c.setFillColor(MUTED)
    c.drawCentredString(x + bar_w / 2, base - 16, str(k))
c.setFont(REG, 11.5)
c.setFillColor(MUTED)
c.drawString(chart_x, base - 36, "Evidence documents a question needs (BrowseComp-Plus, number of questions above each bar)")
rx = chart_x + chart_w + 40
rw = W - M - rx
stat(rx, y, rw, "99.6%", "of BrowseComp-Plus questions need two or more evidence documents (827 of 830)")
stat(rx, y - 116, rw, "100%", "of SynthComp-En questions need three or more evidence chunks", color=BLUE)
text("The search engine has to surface <b>every</b> link in the chain. Poorly described or "
     "broken documents are the ones it misses.", rx, y - 236, rw, style(13.5, leading=19))

# ------------------------------------------- 3b. gold documents and categories
y = slide("BrowseComp-Plus questions have 1 to 9 gold documents; every SynthComp question has exactly one",
          "How many documents hold the answer")
gold_hist = {1: 270, 2: 166, 3: 133, 4: 87, 5: 69, 6: 53, 7: 29, 8: 15, 9: 8}
half = (W - 2 * M - 44) / 2
c.setFont(BOLD, 15)
c.setFillColor(INK)
c.drawString(M, y, "BrowseComp-Plus: gold documents per question")
chart_x, chart_w, base, chart_h = M, half, 150, 170
bar_w = chart_w / len(gold_hist)
peak = max(gold_hist.values())
c.setStrokeColor(RULE)
c.line(chart_x, base, chart_x + chart_w, base)
for i, (k, v) in enumerate(gold_hist.items()):
    h = chart_h * v / peak
    x = chart_x + i * bar_w
    c.setFillColor(BLUE)
    c.rect(x + 6, base, bar_w - 12, max(h, 1.5), fill=1, stroke=0)
    c.setFont(BOLD, 11.5)
    c.setFillColor(INK)
    c.drawCentredString(x + bar_w / 2, base + h + 5, str(v))
    c.setFont(REG, 12)
    c.setFillColor(MUTED)
    c.drawCentredString(x + bar_w / 2, base - 17, str(k))
c.setFont(REG, 11.5)
c.setFillColor(MUTED)
c.drawString(chart_x, base - 36, "Gold documents (number of questions above each bar)")
text("<b>270</b> questions (32.5%) have one gold document; <b>560</b> (67.5%) have two or more. "
     "Average 2.9 gold out of 6.1 evidence documents.", M, base - 50, half, style(13, leading=18))

rx = M + half + 44
c.setFont(BOLD, 15)
c.setFillColor(INK)
c.drawString(rx, y, "SynthComp-En: four question categories")
cols = (0, 130, 220, 280)  # category, questions, gold, evidence
ty = y - 26
c.setFont(BOLD, 11)
c.setFillColor(MUTED)
for dx, head in zip(cols, ("CATEGORY", "QUESTIONS", "GOLD", "EVIDENCE CHUNKS")):
    c.drawString(rx + dx, ty, head)
ty -= 8
for name, n, ev, meaning in (
    ("Bridge (sg)", "182", "3 to 9", "A chain: one chunk leads to the next until the answer is reached."),
    ("Temporal", "102", "3 to 4", "The answer depends on dates or the order of events."),
    ("Star", "56", "3 to 4", "Several independent clues all point to the same answer."),
    ("Container", "55", "3 to 4", "Collect a set of candidates, then pick the right one."),
):
    c.setStrokeColor(RULE)
    c.line(rx, ty, rx + half, ty)
    c.setFont(BOLD, 14)
    c.setFillColor(INK)
    c.drawString(rx + cols[0], ty - 20, name)
    c.setFont(REG, 14)
    c.drawString(rx + cols[1], ty - 20, n)
    c.setFont(BOLD, 14)
    c.setFillColor(BLUE)
    c.drawString(rx + cols[2], ty - 20, "1")
    c.setFont(REG, 14)
    c.setFillColor(INK)
    c.drawString(rx + cols[3], ty - 20, ev)
    text(meaning, rx, ty - 27, half, style(11.5, MUTED, leading=15))
    ty -= 58
text("One gold chunk per question in every category. The other 2 to 8 chunks are supporting steps. "
     "\"Bridge\" is our reading of the <b>sg</b> prefix in the question ids; the authors do not define it.",
     rx, ty - 4, half, style(12, MUTED, leading=16.5))

# ------------------------------------------- 3c. evidence minus gold histogram
y = slide("Most BrowseComp-Plus questions also need supporting documents that do not contain the answer",
          "Evidence minus gold")
gap_hist = {0: 102, 1: 104, 2: 171, 3: 116, 4: 116, 5: 79, 6: 63, 7: 31, 8: 32, 9: 9, 10: 6, 11: 0, 12: 1}
chart_x, chart_w, base, chart_h = M, 560, 96, 240
bar_w = chart_w / len(gap_hist)
peak = max(gap_hist.values())
c.setStrokeColor(RULE)
c.line(chart_x, base, chart_x + chart_w, base)
for i, (k, v) in enumerate(gap_hist.items()):
    h = chart_h * v / peak
    x = chart_x + i * bar_w
    c.setFillColor(ORANGE if k == 0 else BLUE)
    c.rect(x + 5, base, bar_w - 10, max(h, 1.5) if v else 0, fill=1, stroke=0)
    c.setFont(BOLD, 11)
    c.setFillColor(INK)
    c.drawCentredString(x + bar_w / 2, base + h + 5, str(v))
    c.setFont(REG, 11.5)
    c.setFillColor(MUTED)
    c.drawCentredString(x + bar_w / 2, base - 16, str(k))
c.setFont(REG, 11.5)
c.setFillColor(MUTED)
c.drawString(chart_x, base - 36, "Evidence documents minus gold documents, per question (number of questions above each bar)")
rx = chart_x + chart_w + 40
rw = W - M - rx
stat(rx, y, rw, "3.2", "supporting documents per question on average: needed, but without the answer")
stat(rx, y - 116, rw, "728", "of 830 questions (87.7%) need at least one such supporting document", color=BLUE)
text("<b>Difference 0 (orange):</b> for 102 questions, every needed document is labelled as "
     "containing the answer. <b>Largest:</b> one question needs 12 supporting documents.",
     rx, y - 236, rw, style(13, leading=18.5))

# ---------------------------------------------------- 4. what the text looks like
y = slide("The documents are raw web scrapes, and some of them captured nothing useful",
          "What we found")
text("These are complete document bodies, copied exactly as they appear in the corpus.",
     M, y, W - 2 * M, style(15, MUTED))
y -= 34
col = (W - 2 * M - 24) / 2
left = quote(M, y, col, "You need to enable JavaScript to run this app.",
             "BrowseComp-Plus doc 25302 (alphablock.org). <b>Labelled as evidence for question 1058.</b>")
left = quote(M, left - 14, col, "Verifying that you are not a robot...",
             "BrowseComp-Plus doc 70856 (gerberhart.org). The page behind the bot check was never captured.")
quote(M, left - 14, col, "Loading...<br/><br/>Loading",
      "BrowseComp-Plus doc 73941 (nppa.org). Saved before the page finished loading.")
right = quote(M + col + 24, y, col,
              "he Office of Advocacy. \"That's not the job of this office. As far as we're concerned, "
              "no one did anything wrong.\" [...] \"Congress makes appropriations based on that "
              "information.\"<br/><br/>Small businesses suffer",
              "SynthComp-En chunk 6115. <b>This is the gold chunk for one question</b>: it starts in the "
              "middle of a word and stops in the middle of a sentence.", color=BLUE, fill=HexColor("#E8EEF9"))
text("Most documents are not this bad. But they sit in the same collection as the good ones, "
     "and the benchmark counts them.", M + col + 24, right - 18, col, style(14, leading=20))

# ----------------------------------------------------------- 5. missing metadata
y = slide("The biggest gap is not broken text: it is that documents say almost nothing about themselves",
          "Problem 1: missing search metadata")
text("A search engine ranks better when each document carries a title, a short description and "
     "keywords. Share of documents that lack each field:", M, y, W - 2 * M, style(15, leading=21))
y -= 62
half = (W - 2 * M - 40) / 2
c.setFont(BOLD, 15)
c.setFillColor(INK)
c.drawString(M, y, "BrowseComp-Plus (100,195 documents)")
c.drawString(M + half + 40, y, "SynthComp-En (25,303 chunks)")
yy = y - 18
for label, value, share, colr in (
    ("No description", "100%", 1.0, ORANGE), ("No keywords", "100%", 1.0, ORANGE),
    ("No author", "61.5%", 0.615, ORANGE), ("No date", "2.6%", 0.026, BLUE), ("No title", "1.2%", 0.012, BLUE),
):
    yy = hbar(M, yy, half, label, value, share, color=colr, label_w=140)
yy = y - 18
for label, value, share in (
    ("No description", "100%", 1.0), ("No keywords", "100%", 1.0), ("No title", "100%", 1.0),
    ("No web address", "100%", 1.0), ("No date or author", "100%", 1.0),
):
    yy = hbar(M + half + 40, yy, half, label, value, share, color=ORANGE, label_w=150)
text("SynthComp chunks are bare text: a chunk identifier and up to 1,200 characters, nothing else. "
     "This is the gap rewriting is best placed to close, because a model can read the text and write "
     "the missing description and keywords.", M, yy - 14, W - 2 * M, style(14.5, leading=21))

# -------------------------------------------------- 6. thin, failed, duplicated
y = slide("A small but real share of documents are too short, failed to scrape, or are duplicates",
          "Problem 2: thin and broken documents")
cw = (W - 2 * M - 3 * 18) / 4
for i, (number, label, colr) in enumerate((
    ("5,763", "documents with fewer than 100 words (5.75%)", BLUE),
    ("1,459", "documents with under 200 characters of text (1.46%)", BLUE),
    ("3,103", "documents whose text is identical to another document (3.10%)", BLUE),
    ("567", "documents containing failed-scrape text such as \"enable JavaScript\" (0.57%, upper bound)", ORANGE),
)):
    stat(M + i * (cw + 18), y, cw, number, label, color=colr, height=128)
y -= 152
text("<b>It reaches the documents that matter.</b> Of the 5,040 BrowseComp-Plus documents labelled "
     "as evidence or gold:", M, y, W - 2 * M, style(15.5, leading=22))
y -= 36
y = bullets([
    "<b>131</b> have under 500 characters of text, including 57 gold documents.",
    "<b>304</b> have no title, date or author at all.",
    "<b>12</b> match a failed-scrape pattern, and <b>9</b> are exact copies of another document.",
    "<b>None is completely empty.</b> The shortest gold document is 49 characters: a one-line music listing.",
], M, y, W - 2 * M, size=15, gap=8)
text("Every one of these is listed by document id and question id in <b>reports/dataset_quality.md</b>.",
     M, y - 4, W - 2 * M, style(13, MUTED))

# --------------------------------------------------------- 7. synthcomp fragments
y = slide("SynthComp chunks are cut at a fixed length, so most begin or end mid-sentence",
          "Problem 3: fragmented text")
half = (W - 2 * M - 40) / 2
yy = y
for label, value, share in (
    ("All chunks that start mid-sentence", "65.6%", 0.656),
    ("All chunks that end without sentence punctuation", "39.5%", 0.395),
    ("Gold chunks that start mid-sentence", "58.0%", 0.58),
    ("Gold chunks that end without sentence punctuation", "38.5%", 0.385),
):
    yy = hbar(M, yy, half + 60, label, value, share, color=BLUE, label_w=250, row=48)
rx = M + half + 100
rw = W - M - rx
panel(rx, y, rw, 164)
text("<b>How we measured it</b>", rx + 16, y - 14, rw - 32, style(14))
text("A chunk that begins with a lowercase letter starts partway through a sentence. "
     "16,602 of 25,303 chunks do. For 229 of the 395 questions, the single chunk that holds "
     "the answer is one of them.", rx + 16, y - 40, rw - 32, style(13, MUTED, leading=18.5))
text("A reader, or a search engine, sees these chunks with no title and no surrounding context. "
     "A generated title and description gives each fragment a label saying what it is about.",
     M, yy - 24, W - 2 * M, style(15.5, leading=23))

# ------------------------------------------------------------- 8. before / after
y = slide("Rewriting adds a description and keywords on top of each document", "What rewriting produces")
col = (W - 2 * M - 24) / 2
c.setFont(BOLD, 14)
c.setFillColor(MUTED)
c.drawString(M, y, "BEFORE: what the corpus gives us")
c.setFillColor(GREEN)
c.drawString(M + col + 24, y, "AFTER: what the search engine receives")
y -= 16
b1 = quote(M, y, col,
      "title: Arwa University holds annual cultural activities [Archives:2002/20/Local News]<br/>"
      "date: 2002-05-13<br/><br/>BY ABDUH AL-SABRI<br/>YEMEN TIMES STAFF<br/><br/>"
      "Under the sponsorship of the president Ali Abdullah Saleh and under the motto (Jerusalem is "
      "Ours), the Queen Arwa University held its Fifth Cultural Week (FCW) on May 9-11 2002 ...",
      "BrowseComp-Plus doc 5412, a gold document. The text is fine; it just has no summary or search terms.",
      color=MUTED, fill=PANEL, mono_size=11.5)
b2 = quote(M + col + 24, y, col,
      "title: Arwa University holds annual cultural activities ...<br/>"
      "<b>description:</b> A Yemen Times report by Abduh Al-Sabri covers Queen Arwa University's Fifth "
      "Cultural Week, held May 9-11, 2002, under the motto \"Jerusalem is Ours\" ...<br/>"
      "<b>keywords:</b> Queen Arwa University, Fifth Cultural Week, Palestinian Intifada, Yemen Times, "
      "Jerusalem is Ours, Abdulaziz Abdulghani, Yahia Rabah ...<br/>"
      "date: 2002-05-13<br/><br/>(original text follows, unchanged)",
      "Same document after the metadata step. Generated by the model from the document's own text.",
      color=GREEN, fill=GREEN_LIGHT, mono_size=11.5)
text("<b>Description</b> is what gets embedded for meaning-based (vector) search. <b>Keywords</b> "
     "feed exact-term search. <b>Hybrid</b> search uses both.", M, min(b1, b2) - 20, W - 2 * M, style(14.5, leading=21))

# ------------------------------------------------ 8b. why description + keywords
def arrow(x, y_from, y_to, color=MUTED):
    c.setStrokeColor(color)
    c.setFillColor(color)
    c.setLineWidth(1.6)
    c.line(x, y_from, x, y_to + 6)
    path = c.beginPath()
    path.moveTo(x - 5, y_to + 7)
    path.lineTo(x + 5, y_to + 7)
    path.lineTo(x, y_to)
    path.close()
    c.drawPath(path, fill=1, stroke=0)


def label(x, y, content, color=MUTED):
    c.setFont(BOLD, 9.5)
    c.setFillColor(color)
    c.drawString(x, y, content.upper())


def box(x, top, width, height, fill, content, color=INK, size=12.5):
    panel(x, top, width, height, fill=fill, radius=6)
    c.setFont(BOLD, size)
    c.setFillColor(color)
    c.drawCentredString(x + width / 2, top - height / 2 - size * 0.35, content)


def chips(x, top, width, items, highlight=None):
    cx, cy = x, top
    for item in items:
        w = pdfmetrics.stringWidth(item, REG, 11.5) + 18
        if cx + w > x + width:
            cx, cy = x, cy - 28
        on = item == highlight
        c.setFillColor(GREEN if on else WHITE)
        c.setStrokeColor(GREEN if on else RULE)
        c.setLineWidth(1)
        c.roundRect(cx, cy - 22, w, 22, 11, fill=1, stroke=1)
        c.setFont(BOLD if on else REG, 11.5)
        c.setFillColor(WHITE if on else INK)
        c.drawString(cx + 9, cy - 15, item)
        cx += w + 7
    return cy - 22


y = slide("A description lets one embedding stand for the whole document; keywords cover engines that match words",
          "Why we need a description and keywords")
cw = (W - 2 * M - 2 * 20) / 3
ph = y - 58
inner = cw - 28
for i, (name, sub, colr) in enumerate((
    ("Vector search", "One embedding per document", BLUE),
    ("Keyword search", "Matches words; no embeddings", GREEN),
    ("Hybrid search", "Both together; common in production", ORANGE),
)):
    x = M + i * (cw + 20)
    panel(x, y, cw, ph, fill=PANEL)
    c.setFillColor(colr)
    c.rect(x, y - 5, cw, 5, fill=1, stroke=0)
    c.setFont(BOLD, 17)
    c.drawString(x + 14, y - 30, name)
    c.setFont(REG, 11.5)
    c.setFillColor(MUTED)
    c.drawString(x + 14, y - 46, sub)

# -- vector column: how much of a document the embedding model reads
x = M + 14
t = y - 66
label(x, t, "Without a description", ORANGE)
read = 512 / 2197  # common embedding limit over the median document length
c.setFillColor(HexColor("#D9DEE6"))
c.rect(x, t - 30, inner, 22, fill=1, stroke=0)
c.setFillColor(BLUE)
c.rect(x, t - 30, inner * read, 22, fill=1, stroke=0)
c.setFont(BOLD, 10.5)
c.setFillColor(BLUE)
c.drawString(x, t - 43, "read: first 23%")
c.setFillColor(MUTED)
c.drawRightString(x + inner, t - 43, "never read: 77%")
arrow(x + inner / 2, t - 50, t - 68, ORANGE)
box(x, t - 70, inner, 28, ORANGE_LIGHT, "embedding = the opening lines", ORANGE)
t -= 114
label(x, t, "With a description", GREEN)
c.setFillColor(GREEN)
c.rect(x, t - 30, 64, 22, fill=1, stroke=0)
c.setFont(REG, 11)
c.setFillColor(MUTED)
c.drawString(x + 74, t - 23, "about 80 words, all of it read")
arrow(x + inner / 2, t - 36, t - 54, GREEN)
box(x, t - 56, inner, 28, GREEN_LIGHT, "embedding = what the document is about", GREEN, size=11.5)
text("The bar is the median document (2,197 tokens) against a common embedding limit of 512 tokens. "
     "84.5% of documents exceed that limit.", x, t - 92, inner, style(10.5, MUTED, leading=14))

# -- keyword column: the question's word must appear in the document's fields
x = M + cw + 20 + 14
t = y - 66
label(x, t, "The question says")
panel(x, t - 8, inner, 28, fill=WHITE, stroke=RULE, radius=6)
text("... the old city of <b>Sana'a</b> ...", x + 10, t - 13, inner - 20, style(12.5))
arrow(x + inner / 2, t - 40, t - 60, GREEN)
c.setFont(REG, 10.5)
c.setFillColor(GREEN)
c.drawString(x + inner / 2 + 10, t - 54, "exact word match")
t -= 76
label(x, t, "The document's keywords field")
bottom = chips(x, t - 8, inner, ["Sanaa", "Sana'a", "Yemen capital", "Old City of Sanaa", "Bab al-Yemen",
                                 "Al-Saleh Mosque", "Kingdom of Saba"], highlight="Sana'a")
text("Real keywords generated for document 46697 (Wikipedia: Sanaa). Both spellings are stored, so "
     "either one matches, and names, places and dates become directly searchable.",
     x, bottom - 12, inner, style(10.5, MUTED, leading=14))

# -- hybrid column: both fields feed one ranking
x = M + 2 * (cw + 20) + 14
t = y - 66
hw = (inner - 12) / 2
label(x, t, "Each field feeds one half")
for j, (field, how, fill, colr) in enumerate((
    ("keywords", "word matching", GREEN_LIGHT, GREEN), ("description", "meaning matching", HexColor("#DCE7F8"), BLUE),
)):
    bx = x + j * (hw + 12)
    panel(bx, t - 8, hw, 46, fill=fill, radius=6)
    c.setFont(BOLD, 13)
    c.setFillColor(colr)
    c.drawCentredString(bx + hw / 2, t - 27, field)
    c.setFont(REG, 10.5)
    c.setFillColor(INK)
    c.drawCentredString(bx + hw / 2, t - 43, how)
    arrow(bx + hw / 2, t - 58, t - 78, colr)
box(x, t - 80, inner, 30, ORANGE_LIGHT, "combined ranking", ORANGE)
arrow(x + inner / 2, t - 114, t - 132, ORANGE)
t -= 140
label(x, t, "Results")
for rank, share in ((1, 1.0), (2, 0.78), (3, 0.56)):
    c.setFont(BOLD, 11)
    c.setFillColor(MUTED)
    c.drawString(x, t - 8 - rank * 18, f"{rank}.")
    c.setFillColor(HexColor("#E3A67F"))
    c.rect(x + 18, t - 11 - rank * 18, (inner - 18) * share, 11, fill=1, stroke=0)
text("One enriched document, carrying both fields, works for keyword, vector and hybrid search.",
     x, t - 80, inner, style(10.5, MUTED, leading=14))

# -------------------------------------------------- 9. fixes / does not fix
y = slide("Rewriting improves how documents are found, but it cannot bring back missing content",
          "Being clear about the limits")
col = (W - 2 * M - 24) / 2
panel(M, y, col, 300, fill=GREEN_LIGHT)
text("<b>What it fixes</b>", M + 18, y - 16, col - 36, style(17, GREEN))
bullets([
    "Missing descriptions and keywords, for every document.",
    "Missing titles, including all 25,303 SynthComp chunks.",
    "Fragments with no context: each one gets a label saying what it is about.",
    "Optionally, messy layout: headings, lists and tables restored as Markdown.",
], M + 18, y - 52, col - 36, size=14.5, gap=9)
panel(M + col + 24, y, col, 300, fill=ORANGE_LIGHT)
text("<b>What it does not fix</b>", M + col + 42, y - 16, col - 36, style(17, ORANGE))
bullets([
    "Pages that never scraped. \"Enable JavaScript\" has nothing to rewrite.",
    "Chunks cut mid-sentence. The missing words are not in the corpus.",
    "Duplicate documents. These need removing, not rewriting.",
    "<b>Risk:</b> a model rewriting the body can change a name, date or number. "
    "In a test it silently \"corrected\" a phrase in the source.",
], M + col + 42, y - 52, col - 36, size=14.5, gap=9)
text("This is why the default keeps every document's text exactly as it is and only adds metadata on top.",
     M, y - 318, W - 2 * M, style(15, leading=21))

# -------------------------------------------------------------- 10. two options
y = slide("Adding metadata costs about a tenth of a full rewrite and carries no risk to the text",
          "Two ways to do it")
col = (W - 2 * M - 24) / 2
for i, (name, tag, colr, fill, rows, note) in enumerate((
    ("Option A: add metadata only", "Recommended first step", GREEN, GREEN_LIGHT,
     [("BrowseComp-Plus", "about $50"), ("SynthComp-En", "about $6")],
     "Document text is untouched. One model call per document writes the title, description and keywords."),
    ("Option B: rewrite the text as well", "Only if a test shows it helps", ORANGE, ORANGE_LIGHT,
     [("BrowseComp-Plus", "about $560"), ("SynthComp-En", "about $11")],
     "The model also restructures each body as Markdown. Long documents drive the cost: the top 1% of "
     "documents hold 30% of all the text."),
)):
    x = M + i * (col + 24)
    panel(x, y, col, 268, fill=fill)
    c.setFont(BOLD, 11)
    c.setFillColor(colr)
    c.drawString(x + 18, y - 26, tag.upper())
    c.setFont(BOLD, 19)
    c.setFillColor(INK)
    c.drawString(x + 18, y - 52, name)
    yy = y - 78
    for label, cost in rows:
        c.setFont(REG, 14.5)
        c.setFillColor(INK)
        c.drawString(x + 18, yy - 16, label)
        c.setFont(BOLD, 22)
        c.setFillColor(colr)
        c.drawRightString(x + col - 18, yy - 18, cost)
        yy -= 38
    text(note, x + 18, yy - 8, col - 36, style(13, INK, leading=18.5))
text("Estimates use the model's Bedrock prices ($0.11 per million input tokens, $0.55 per million "
     "output tokens) and token counts measured on every document. Ratios come from a small sample, "
     "so treat the totals as rough.", M, y - 286, W - 2 * M, style(12.5, MUTED, leading=17.5))

# ------------------------------------------------------------ 11. how we test it
y = slide("We should prove the benefit with an experiment, not assume it", "How we will know it works")
text("Take a set of questions with their evidence and distractor documents, index them three ways, "
     "and measure how well search finds the labelled evidence.", M, y, W - 2 * M, style(15.5, leading=22))
y -= 66
cw = (W - 2 * M - 2 * 44) / 3
labels = (
    ("1. Original", "The corpus exactly as released. This is the baseline.", PANEL, INK),
    ("2. Original + metadata", "Same text, plus generated title, description and keywords.", GREEN_LIGHT, GREEN),
    ("3. Fully rewritten", "Metadata plus the body restructured as Markdown.", ORANGE_LIGHT, ORANGE),
)
for i, (name, note, fill, colr) in enumerate(labels):
    x = M + i * (cw + 44)
    panel(x, y, cw, 112, fill=fill)
    text(f"<b>{name}</b>", x + 16, y - 14, cw - 32, style(16, colr))
    text(note, x + 16, y - 44, cw - 32, style(13, INK, leading=18))
    if i < 2:
        c.setFont(BOLD, 15)
        c.setFillColor(MUTED)
        c.drawCentredString(x + cw + 22, y - 62, "vs")
y -= 136
bullets([
    "<b>Measure:</b> how many evidence and gold documents appear in the top results, for keyword, "
    "vector and hybrid search.",
    "<b>If 2 beats 1:</b> metadata is worth doing, and we have the cheap, safe result.",
    "<b>If 3 beats 2:</b> we have evidence that rewriting the text itself is justified.",
    "<b>Safety check for 3:</b> confirm each answer still appears in its rewritten gold documents.",
], M, y, W - 2 * M, size=14.5, gap=8)

# ------------------------------------------------------------------ 12. summary
y = slide("Summary: the corpus is searchable but under-described, and that is what we propose to fix",
          "Takeaways")
y = bullets([
    "<b>The need is real.</b> Almost every question depends on several documents, and the documents "
    "carry no descriptions or keywords; SynthComp chunks have no titles either.",
    "<b>Some documents are damaged</b>, including a few labelled as evidence. Rewriting cannot repair "
    "those; we report them as a limitation of the benchmarks.",
    "<b>Start with metadata.</b> About $56 for both corpora, document text left untouched.",
    "<b>Test before going further.</b> A three-way comparison tells us whether a full rewrite "
    "(about $570) earns its cost and its risk.",
], M, y, W - 2 * M, size=16.5, gap=14)
panel(M, y - 6, W - 2 * M, 74, fill=HexColor("#E8EEF9"))
text("<b>Decision needed:</b> approval to run the metadata step on both corpora, and agreement on the "
     "three-way experiment as the evidence for the paper.", M + 18, y - 20, W - 2 * M - 36,
     style(15.5, leading=22))

c.save()
print(f"wrote {OUT} ({page_no} slides)")
