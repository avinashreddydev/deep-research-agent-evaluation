"""Generate reports/dataset_quality.md: scraping-quality statistics for the
BrowseComp-Plus and SynthComp-En corpora, with the query ids affected.

Usage: uv run python scripts/dataset_quality_report.py [data_dir] [output.md]

The report quotes corpus text only (already public in plain text); it never
includes decrypted queries or answers.
"""

import collections
import glob
import hashlib
import json
import re
import sys
from pathlib import Path

import pyarrow.parquet as pq

DATA = Path(sys.argv[1] if len(sys.argv) > 1 else "data")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "reports/dataset_quality.md")

FRONTMATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*\n?", re.S)
EMPTY_VALUES = {"", "null", "none", "~"}
SCRAPE_FAILURE = re.compile(
    r"(page not found|404 not found|access denied|enable javascript|are you a robot"
    r"|not a robot|captcha|403 forbidden|just a moment|subscribe to continue"
    r"|sign in to continue|authentication challenge|#redirect)",
    re.I,
)


def split(text):
    match = FRONTMATTER.match(text)
    if not match:
        return None, text
    meta = {}
    for line in match.group(1).splitlines():
        key, sep, value = line.partition(":")
        if sep:
            meta[key.strip().lower()] = value.strip().strip("'\"")
    return meta, text[match.end():]


def pct(a, b):
    return f"{a:,} ({100 * a / b:.2f}%)"


def cell(text, limit=110):
    text = " ".join(text.split()).replace("|", "\\|")
    return text if len(text) <= limit else text[: limit - 1] + "…"


def ids(values):
    return ", ".join(sorted(set(values), key=lambda v: (len(v), v)))


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


# --------------------------------------------------------------- BrowseComp-Plus
docs = {}  # docid -> dict(chars, words, fm, url, body-snippet, marker, hash)
corpus = collections.Counter()
for path in sorted(glob.glob(str(DATA / "browsecomp-plus-corpus/raw/data/*.parquet"))):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=500):
        for row in batch.to_pylist():
            text = row["text"] or ""
            meta, body = split(text)
            body = body.strip()
            marker = SCRAPE_FAILURE.search(body[:5000])
            docs[row["docid"]] = {
                "chars": len(body),
                "words": len(body.split()),
                "fm": meta is not None,
                "url": row.get("url") or "",
                "snippet": body[:300],
                "marker": marker.group(0) if marker else None,
                "hash": hashlib.md5(body.encode()).hexdigest(),
            }
            corpus["n"] += 1
            corpus["empty"] += not body
            corpus["lt50"] += len(body) < 50
            corpus["lt200"] += len(body) < 200
            corpus["lt500"] += len(body) < 500
            corpus["lt100w"] += len(body.split()) < 100
            corpus["marker"] += marker is not None
            corpus["no_fm"] += meta is None
            if meta is not None:
                title = meta.get("title", "")
                corpus["only_title"] += bool(body and title and not body.replace(title, "").strip())
                for key in ("title", "author", "date"):
                    corpus[f"no_{key}"] += meta.get(key, "").lower() in EMPTY_VALUES
            else:
                for key in ("title", "author", "date"):
                    corpus[f"no_{key}"] += 1
hash_counts = collections.Counter(d["hash"] for d in docs.values())
corpus["dup"] = sum(c for c in hash_counts.values() if c > 1)

roles = collections.defaultdict(lambda: {"gold": [], "evidence": []})  # docid -> query ids
evidence_per_query, gold_per_query = {}, {}
answer_not_in_gold = []


def norm(s):
    return re.sub(r"\s+", " ", s.lower()).strip()


with open(DATA / "browsecomp-plus/decrypted/browsecomp_plus_decrypted.jsonl", encoding="utf-8") as fh:
    for line in fh:
        row = json.loads(line)
        qid = row["query_id"]
        gold = {d["docid"] for d in row["gold_docs"]}
        evidence = {d["docid"] for d in row["evidence_docs"]}
        gold_per_query[qid], evidence_per_query[qid] = len(gold), len(evidence)
        for d in gold:
            roles[d]["gold"].append(qid)
        for d in evidence - gold:
            roles[d]["evidence"].append(qid)
        answer = norm(row["answer"])
        if not any(answer in norm(d["text"]) for d in row["gold_docs"]):
            answer_not_in_gold.append(qid)

gold_ids = {d for d, r in roles.items() if r["gold"]}
labelled = set(roles)
nq = len(evidence_per_query)


def role_of(docid):
    return "gold" if roles[docid]["gold"] else "evidence"


def queries_of(docid):
    return ids(roles[docid]["gold"] + roles[docid]["evidence"])


def labelled_rows(selected):
    return [
        (d, role_of(d), queries_of(d), docs[d]["chars"], cell(docs[d]["url"], 70), cell(docs[d]["snippet"]))
        for d in sorted(selected, key=lambda d: (docs[d]["chars"], d))
    ]


def subset_stats(name, subset):
    n = len(subset)
    lengths = sorted(docs[d]["chars"] for d in subset)
    return (
        name, f"{n:,}", sum(docs[d]["chars"] == 0 for d in subset),
        sum(docs[d]["chars"] < 200 for d in subset), sum(docs[d]["chars"] < 500 for d in subset),
        sum(docs[d]["chars"] < 1000 for d in subset), sum(not docs[d]["fm"] for d in subset),
        lengths[0], lengths[n // 2],
    )


short = [d for d in labelled if docs[d]["chars"] < 500]
flagged = [d for d in labelled if docs[d]["marker"]]
no_fm = [d for d in labelled if not docs[d]["fm"]]
dup_labelled = [d for d in labelled if hash_counts[docs[d]["hash"]] > 1]
ev_hist = collections.Counter(evidence_per_query.values())
gold_hist = collections.Counter(gold_per_query.values())
n = corpus["n"]

# ------------------------------------------------------------------ SynthComp-En
sc = {}
for path in glob.glob(str(DATA / "synthcomp/raw/En/benchmark/data/corpus/*.parquet")):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=5000):
        for row in batch.to_pylist():
            sc[str(row["docid"])] = (row["text"] or "").strip()


def qrels(path):
    mapping = collections.defaultdict(set)
    for line in open(path):
        parts = line.split()
        if len(parts) >= 3:
            mapping[parts[0]].add(parts[2])
    return mapping


base = DATA / "synthcomp/raw/En/benchmark/data/topics-qrels"
sc_gold, sc_ev = qrels(base / "qrel_golds.txt"), qrels(base / "qrel_evidence.txt")
sc_gold_ids = set().union(*sc_gold.values())
sc_ev_ids = set().union(*sc_ev.values())
sc_role = collections.defaultdict(lambda: {"gold": [], "evidence": []})
for qid, dset in sc_gold.items():
    for d in dset:
        sc_role[d]["gold"].append(qid)
for qid, dset in sc_ev.items():
    for d in dset - sc_gold[qid]:
        sc_role[d]["evidence"].append(qid)


def midstart(t):
    return bool(t) and t[0].islower()


def midend(t):
    return bool(t) and t[-1] not in ".!?\"')”’"


def sc_stats(name, subset):
    texts = [sc[d] for d in subset if d in sc]
    m = len(texts)
    lengths = sorted(map(len, texts))
    return (
        name, f"{m:,}", sum(not t for t in texts), sum(len(t) < 200 for t in texts),
        sum(len(t) < 500 for t in texts), pct(sum(map(midstart, texts)), m),
        pct(sum(map(midend, texts)), m), lengths[0], lengths[m // 2],
    )


sc_ev_hist = collections.Counter(len(v) for v in sc_ev.values())
sc_short = sorted((d for d in sc_role if d in sc and len(sc[d]) < 500), key=lambda d: (len(sc[d]), d))
sc_missing = sorted((sc_gold_ids | sc_ev_ids) - sc.keys())
sc_gold_mid = sorted(q for q, dset in sc_gold.items() if any(midstart(sc.get(d, "")) for d in dset))

# ------------------------------------------------------------------------ report
R = []
add = R.append


def gap_section(heading, evidence_counts, gold_counts, unique_evidence, unique_gold, noun, list_ids=False):
    """Evidence-minus-gold: supporting documents that do not hold the answer."""
    gaps = {q: evidence_counts[q] - gold_counts[q] for q in evidence_counts}
    total = len(gaps)
    hist = collections.Counter(gaps.values())
    ev_sum, gold_sum = sum(evidence_counts.values()), sum(gold_counts.values())
    add(f"{heading}\n")
    add(
        f"The gap between the two counts is the number of supporting {noun}s a query needs "
        f"that do not contain the final answer.\n"
    )
    add(table(["Measure", "Value"], [
        ("Evidence labels, summed over queries", f"{ev_sum:,}"),
        ("Gold labels, summed over queries", f"{gold_sum:,}"),
        ("Evidence-only labels (difference)", f"{ev_sum - gold_sum:,}"),
        (f"Unique evidence {noun}s", f"{unique_evidence:,}"),
        (f"Unique gold {noun}s", f"{unique_gold:,}"),
        (f"Unique evidence-only {noun}s", f"{unique_evidence - unique_gold:,}"),
        ("Mean evidence per query", f"{ev_sum / total:.2f}"),
        ("Mean gold per query", f"{gold_sum / total:.2f}"),
        ("Mean difference per query", f"{(ev_sum - gold_sum) / total:.2f}"),
        ("Range of the difference", f"{min(gaps.values())}–{max(gaps.values())}"),
    ]))
    add("")
    add(table(["Evidence minus gold", "Queries", "Share"],
              [(k, hist[k], f"{100 * hist[k] / total:.1f}%") for k in sorted(hist)]))
    zero = [q for q, g in gaps.items() if g == 0]
    add(f"\nQueries where every evidence {noun} is also gold (difference 0): {len(zero)}\n")
    if list_ids:
        add(f"#### Query ids by evidence minus gold\n")
        for k in sorted(hist):
            group = [q for q, g in gaps.items() if g == k]
            add(f"**Difference {k} ({len(group)} queries)**\n\n{ids(group)}\n")

add("# Dataset quality: BrowseComp-Plus and SynthComp-En\n")
add(
    "Scraping-quality statistics for the two corpora, with the query ids whose gold or "
    "evidence documents are affected. Generated by `scripts/dataset_quality_report.py`. "
    "Document excerpts come from the public plain-text corpora; no decrypted query or "
    "answer text is included.\n"
)
add("## Summary\n")
add(f"- **No document is empty** in either corpus, and **no gold document is empty**.")
add(
    f"- BrowseComp-Plus: {pct(corpus['lt200'], n)} of documents have a body under 200 characters, "
    f"{pct(corpus['marker'], n)} contain scrape-failure text, {pct(corpus['dup'], n)} share an "
    f"identical body with another document, and {pct(corpus['no_author'], n)} have no author."
)
add(
    f"- Among the {len(labelled):,} BrowseComp-Plus documents labelled gold or evidence, "
    f"{len(short)} have a body under 500 characters, {len(flagged)} match a scrape-failure "
    f"pattern and {len(no_fm)} have no frontmatter."
)
add(
    f"- Multiple evidence is the norm: {pct(sum(c for k, c in ev_hist.items() if k >= 2), nq)} of "
    f"BrowseComp-Plus queries and all {len(sc_ev)} SynthComp-En queries need at least two evidence documents."
)
add(
    f"- SynthComp-En chunks are fixed windows of at most 1,200 characters: "
    f"{pct(sum(map(midstart, sc.values())), len(sc))} start with a lowercase letter (mid-sentence) and "
    f"none carries a title, URL, date or author.\n"
)

add("## 1. BrowseComp-Plus corpus\n")
add(f"{n:,} documents. \"Body\" is the text after the leading `--- ... ---` frontmatter block.\n")
add(table(["Check", "Documents"], [
    ("Empty body", pct(corpus["empty"], n)),
    ("Body under 50 characters", pct(corpus["lt50"], n)),
    ("Body under 200 characters", pct(corpus["lt200"], n)),
    ("Body under 500 characters", pct(corpus["lt500"], n)),
    ("Body under 100 words", pct(corpus["lt100w"], n)),
    ("Body is only the title repeated", pct(corpus["only_title"], n)),
    ("Scrape-failure text in the first 5,000 characters", pct(corpus["marker"], n)),
    ("Identical body shared with another document", pct(corpus["dup"], n)),
    ("No frontmatter block", pct(corpus["no_fm"], n)),
    ("No title", pct(corpus["no_title"], n)),
    ("No author", pct(corpus["no_author"], n)),
    ("No date", pct(corpus["no_date"], n)),
]))
add(
    "\nScrape-failure text is matched with a pattern (\"enable JavaScript\", \"not a robot\", "
    "\"page not found\", \"access denied\", \"captcha\", \"#REDIRECT\" and similar). On long "
    "documents a match can be incidental, so the count is an upper bound.\n"
)

add("## 2. BrowseComp-Plus gold and evidence documents\n")
add(
    f"{nq} queries; {len(gold_ids):,} unique gold documents and {len(labelled):,} unique evidence "
    "documents (every gold document is also an evidence document).\n"
)
add(table(
    ["Set", "Docs", "Empty", "<200 chars", "<500 chars", "<1,000 chars", "No frontmatter", "Shortest", "Median"],
    [subset_stats("Gold", gold_ids), subset_stats("Evidence (incl. gold)", labelled)],
))

add(f"\n### 2.1 Gold and evidence documents with a body under 500 characters ({len(short)})\n")
add("Role is `gold` if the document is gold for any query, otherwise `evidence`.\n")
add(table(["Doc id", "Role", "Query ids", "Chars", "URL", "Body excerpt"], labelled_rows(short)))

add(f"\n### 2.2 Gold and evidence documents matching a scrape-failure pattern ({len(flagged)})\n")
add("Check the excerpt and length before citing a row: short documents are real failures, long ones may only mention the phrase.\n")
add(table(
    ["Doc id", "Role", "Query ids", "Chars", "Matched text", "URL", "Body excerpt"],
    [(d, role_of(d), queries_of(d), docs[d]["chars"], cell(docs[d]["marker"]), cell(docs[d]["url"], 70), cell(docs[d]["snippet"], 90))
     for d in sorted(flagged, key=lambda d: (docs[d]["chars"], d))],
))

add(f"\n### 2.3 Gold and evidence documents with no frontmatter ({len(no_fm)})\n")
add("These have no title, date or author. Listed per query.\n")
by_query = collections.defaultdict(list)
for d in no_fm:
    for q in roles[d]["gold"]:
        by_query[q].append(f"{d} (gold)")
    for q in roles[d]["evidence"]:
        by_query[q].append(f"{d} (evidence)")
add(table(["Query id", "Doc ids"], [(q, ", ".join(sorted(v))) for q, v in sorted(by_query.items(), key=lambda kv: (len(kv[0]), kv[0]))]))

add(f"\n### 2.4 Gold and evidence documents whose body duplicates another document ({len(dup_labelled)})\n")
add(table(["Doc id", "Role", "Query ids", "Chars", "Copies in corpus"],
          [(d, role_of(d), queries_of(d), docs[d]["chars"], hash_counts[docs[d]["hash"]])
           for d in sorted(dup_labelled, key=lambda d: (len(d), d))]))

add("\n## 3. BrowseComp-Plus: evidence needed per query\n")
add(table(["Evidence docs", "Queries"], [(k, ev_hist[k]) for k in sorted(ev_hist)]))
add("")
add(table(["Gold docs", "Queries"], [(k, gold_hist[k]) for k in sorted(gold_hist)]))
add("")
for label, test in (("At least 2", 2), ("At least 3", 3), ("At least 5", 5)):
    add(f"- {label} evidence documents: {pct(sum(c for k, c in ev_hist.items() if k >= test), nq)}")
add(f"- Mean evidence documents per query: {sum(evidence_per_query.values()) / nq:.2f}; mean gold: {sum(gold_per_query.values()) / nq:.2f}")
add(f"- Queries with a single evidence document: {ids(q for q, c in evidence_per_query.items() if c == 1)}")
add(f"- Queries with 12 or more evidence documents: {ids(q for q, c in evidence_per_query.items() if c >= 12)}")
add(f"- Queries with a single gold document: {sum(c == 1 for c in gold_per_query.values())}; with two or more: {sum(c >= 2 for c in gold_per_query.values())}\n")

gap_section("### 3.1 Evidence versus gold document counts", evidence_per_query, gold_per_query, len(labelled), len(gold_ids), "document", list_ids=True)

add(f"### 3.2 Queries whose answer string does not appear in any gold document ({len(answer_not_in_gold)})\n")
add(
    "Case-insensitive, whitespace-normalised exact match of the answer string. A miss does not "
    "prove missing data: the answer may be worded differently or need inference.\n"
)
add(ids(answer_not_in_gold) + "\n")

add("### 3.3 Gold documents per query\n")
add(
    "A gold document is an evidence document that also contains the final answer. The labels do "
    "not say whether every gold document of a query is required: several may state the same "
    "answer (one would suffice) or each may hold a part of it (all are needed).\n"
)
add(table(["Gold docs", "Queries", "Share"],
          [(k, gold_hist[k], f"{100 * gold_hist[k] / nq:.1f}%") for k in sorted(gold_hist)]))
add(f"\n- Mean gold documents per query: {sum(gold_per_query.values()) / nq:.2f}")
add(f"- Queries with two or more gold documents: {pct(sum(c >= 2 for c in gold_per_query.values()), nq)}\n")
add("#### Query ids by number of gold documents\n")
for k in sorted(gold_hist):
    group = [q for q, c in gold_per_query.items() if c == k]
    add(f"**{k} gold document{'s' if k > 1 else ''} ({len(group)} queries)**\n\n{ids(group)}\n")

add("## 4. SynthComp-En\n")
add(f"{len(sc):,} chunks with `docid` and `text` only; {len(sc_gold)} queries.\n")
add(table(
    ["Set", "Chunks", "Empty", "<200 chars", "<500 chars", "Starts lowercase", "Ends without sentence punctuation", "Shortest", "Median"],
    [sc_stats("Whole corpus", sc.keys()), sc_stats("Gold", sc_gold_ids), sc_stats("Evidence (incl. gold)", sc_ev_ids)],
))
add("")
add(table(["Evidence chunks", "Queries"], [(k, sc_ev_hist[k]) for k in sorted(sc_ev_hist)]))
add("")
add(f"- Every query has exactly {ids(str(len(v)) for v in sc_gold.values())} gold chunk(s) and at least {min(sc_ev_hist)} evidence chunks.")
add(f"- Queries with 6 or more evidence chunks: {ids(q for q, v in sc_ev.items() if len(v) >= 6)}")
add(f"- Gold or evidence chunk ids missing from the corpus: {len(sc_missing)}{' (' + ', '.join(sc_missing) + ')' if sc_missing else ''}\n")

gap_section("### 4.1 Evidence versus gold chunk counts", {q: len(v) for q, v in sc_ev.items()}, {q: len(sc_gold[q]) for q in sc_ev}, len(sc_ev_ids), len(sc_gold_ids), "chunk")

add(f"### 4.2 Gold and evidence chunks under 500 characters ({len(sc_short)})\n")
add(table(
    ["Chunk id", "Role", "Query ids", "Chars", "Excerpt"],
    [(d, "gold" if sc_role[d]["gold"] else "evidence", ids(sc_role[d]["gold"] + sc_role[d]["evidence"]), len(sc[d]), cell(sc[d]))
     for d in sc_short],
))
add(f"\n### 4.3 Queries whose gold chunk starts mid-sentence ({len(sc_gold_mid)})\n")
add("The gold chunk begins with a lowercase letter, so its opening sentence is cut off.\n")
add(", ".join(sc_gold_mid) + "\n")

MECHANISMS = {
    "sg": ("Bridge (presumed)", "Multi-hop linking: several chunks must be connected through intermediate bridge entities or facts, each hop leading to the next."),
    "star": ("Star", "Intersection of constraints: several independent clues each point to the same target entity."),
    "container": ("Container", "Candidate-set construction: a set of candidates must be collected or narrowed down and the correct one identified."),
    "temporal": ("Temporal", "Time-dependent: the answer depends on dates, event order, historical state or other temporal constraints."),
}
add("### 4.4 Gold chunks per query and challenge mechanisms\n")
add(
    f"Every query has exactly one gold chunk ({len(sc_gold_ids)} unique gold chunks for {len(sc_gold)} queries; "
    "no chunk is gold for two queries). The remaining evidence chunks are supporting steps, and the "
    "dataset card states that each supporting chunk was tested for necessity by ablation.\n"
)
add(
    "The query id prefix gives the challenge mechanism. Definitions are from the dataset card. "
    "The card names the fourth mechanism \"Bridge\" but no query id uses that word; `sg` is the "
    "only remaining prefix and probably stands for \"subgraph\". That mapping is an inference, "
    "not something the authors state.\n"
)
mech = collections.defaultdict(list)
for qid in sc_ev:
    mech[qid.rsplit("_", 1)[0]].append(qid)
add(table(
    ["Prefix", "Mechanism", "Queries", "Gold chunks", "Evidence chunks (range)", "Mean evidence", "What the question requires"],
    [(f"`{m}`", MECHANISMS.get(m, ("?", "?"))[0], len(q), ids(str(len(sc_gold[x])) for x in q),
      f"{min(len(sc_ev[x]) for x in q)}–{max(len(sc_ev[x]) for x in q)}",
      f"{sum(len(sc_ev[x]) for x in q) / len(q):.2f}", MECHANISMS.get(m, ("?", "?"))[1])
     for m, q in sorted(mech.items(), key=lambda kv: -len(kv[1]))],
))
add("\n#### Query ids by mechanism\n")
add("Within each mechanism, ids are grouped by the number of evidence chunks the query needs.\n")
for m, q in sorted(mech.items(), key=lambda kv: -len(kv[1])):
    add(f"**`{m}` — {MECHANISMS.get(m, ('?',))[0]} ({len(q)} queries)**\n")
    by_count = collections.defaultdict(list)
    for x in q:
        by_count[len(sc_ev[x])].append(x)
    for k in sorted(by_count):
        add(f"- {k} evidence chunks ({len(by_count[k])}): {', '.join(sorted(by_count[k]))}")
    add("")
add(
    "\nThe released files contain no depth or difficulty-tier labels, although the dataset card "
    "says questions were stratified by mechanism, depth and difficulty tier.\n"
)

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text("\n".join(R), encoding="utf-8")
print(f"wrote {OUT} ({len(R)} blocks): labelled short {len(short)}, flagged {len(flagged)}, "
      f"no frontmatter {len(no_fm)}, duplicates {len(dup_labelled)}, answer misses {len(answer_not_in_gold)}, "
      f"synthcomp short {len(sc_short)}, gold mid-sentence {len(sc_gold_mid)}")
