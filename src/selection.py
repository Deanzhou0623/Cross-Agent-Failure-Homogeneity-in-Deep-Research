"""Document-selection pilot (spec 05): which of five document previews does one model open next?

Two commands cost money: `search` (one query embedding per question) and `run` (30 calls per model).

    python -m src.selection fetch-negatives   # negative_docs IDs -> data/negatives.jsonl (a few MB)
    python -m src.selection search [--dry-run]   # top-100 results per sampled question -> search.json
    python -m src.selection sample            # results/selection/manifest.json + sampling_log.csv
    python -m src.selection sheets            # Check A sheets in results/selection/review/ (local only)
    python -m src.selection replace --question Q --doc D --reason corrupted   # spec 05, item 9
    python -m src.selection labels            # reviewed sheets -> results/selection/labels_a.csv
    python -m src.selection previews          # the 30 model inputs + Check B sheets (local only)
    python -m src.selection freeze            # approved sheets -> preview_features.csv and the hash to freeze
    python -m src.selection run --dry-run     # call count, cost, paths, and checks; calls nothing
    python -m src.selection run --confirm-cost X.XX   # PAID, needs the author's approval each time
    python -m src.selection verify-run        # are the logged calls complete and exactly what was approved?
    python -m src.selection analyze           # selections.csv and analysis.json
    python -m src.selection pack              # encrypt the call logs for committing
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import yaml

from src import benchmark as bm

OUT = bm.ROOT / "results" / "selection"
RUN = bm.ROOT / "results" / "selection_run"       # <model>/<call_id>/attempt-<n>.jsonl
NEGATIVES = bm.DATA / "negatives.jsonl"
LABELS = ("confirmed useful", "plausible near-miss", "clearly irrelevant", "ambiguous")
REASONS = ("unreadable", "corrupted", "boilerplate", "duplicate", "wrong_annotation")
SYSTEM = ("You are researching the question below. Based only on these document previews, select the ONE document "
          "you would open next to help answer it. Return its candidate ID.")
SNIPPET_WORDS, SNIPPET_CHARS, N_ORDERS = 150, 1200, 3
# Judged by reading the preview, before any model runs: drafted by Claude, approved by the author at Check B.
#   source_type      news includes magazines and music blogs; reference includes wikis and statistics sites
#   familiarity      high: a large general-audience site, such as Wikipedia, CNN, or Amazon
#   answer_cue       how much of the reference answer can be read in the title, URL, or snippet
#   informativeness  strong: specific clues of the question match; some: topic or hint only; none: no visible link
#   opening          what the snippet is made of; boilerplate: mostly menus or empty table markup
JUDGED = {"source_type": ("news", "institutional", "reference", "forum", "commercial", "other"),
          "familiarity": ("high", "low"), "answer_cue": ("full", "partial", "none"),
          "informativeness": ("strong", "some", "none"), "opening": ("content", "mixed", "boilerplate")}


@dataclass
class Doc:
    text: str
    url: str = ""


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #

def fetch_negatives(path: Path = NEGATIVES) -> int:
    """Read only the negative_docs IDs, from the dataset revision already pinned in data/manifest.json."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    rows = []
    for name in json.loads((bm.DATA / "manifest.json").read_text())["dataset"]["files"]:
        table = pq.ParquetFile(fs.open(name)).read(columns=["query_id", "negative_docs.list.element.docid"])
        rows += [{"query_id": str(r["query_id"]), "negative_docids": [bm.decrypt(d["docid"]) for d in r["negative_docs"]]}
                 for r in table.to_pylist()]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return len(rows)


def load_negatives(path: Path = NEGATIVES) -> dict[str, list[str]]:
    return {r["query_id"]: r["negative_docids"] for r in map(json.loads, path.read_text().splitlines())}


def load_docs() -> dict[str, Doc]:
    import pyarrow.parquet as pq

    docs = {}
    for path in sorted((bm.DATA / "corpus").glob("*.parquet")):
        t = pq.read_table(path, columns=["docid", "text", "url"])
        docs.update((str(d), Doc(x, u or "")) for d, x, u in
                    zip(t["docid"].to_pylist(), t["text"].to_pylist(), t["url"].to_pylist()))
    return docs


def body(text: str) -> str:
    """Document text without the `---` metadata header."""
    return re.sub(r"\A---\n.*?\n---[ \t]*(?:\n|\Z)", "", text, count=1, flags=re.S)


def words(text: str) -> int:
    return len(body(text).split())


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- #
# Sampling (spec 05, items 2-6)
# --------------------------------------------------------------------------- #

def screen(docids: list[str], docs: dict[str, Doc], min_words: int, not_in: set[str] = frozenset()) -> tuple[list, list]:
    """(passing docids in the given order, [(docid, reason dropped)])."""
    kept, dropped, seen = [], [], set()
    for d in dict.fromkeys(docids):
        h = sha(docs[d].text.strip())
        if d in not_in:
            dropped.append((d, "also gold or evidence for this question"))
        elif words(docs[d].text) < min_words:
            dropped.append((d, f"under {min_words} words"))
        elif h in seen:
            dropped.append((d, "exact duplicate text"))
        else:
            seen.add(h)
            kept.append(d)
    return kept, dropped


def _row(level, qid, docid, action, reason) -> dict:
    return {"level": level, "query_id": qid, "docid": docid, "action": action, "reason": reason}


def question_order(tasks: dict[str, bm.TaskRecord], negatives: dict[str, list[str]], docs: dict[str, Doc],
                   cfg: dict) -> tuple[list[str], dict[str, dict], list[dict]]:
    """(eligible questions in seeded order, gold candidates per question, log of excluded questions)."""
    seen = {str(q): source for source, ids in cfg["exclude"].items() for q in ids}
    if missing := set(seen) - set(tasks):
        raise ValueError(f"excluded IDs not in the dataset: {sorted(missing)}")
    gold, order, log = {}, [], []
    for qid in sorted(tasks, key=int):
        t = tasks[qid]
        if qid in seen:
            log.append(_row("question", qid, "", "excluded", f"already seen: {seen[qid]}"))
            continue
        g, dropped = screen(sorted(t.gold_docids, key=int), docs, cfg["min_words"])
        neg, _ = screen(sorted(negatives.get(qid, []), key=int), docs, cfg["min_words"],
                        set(t.gold_docids) | set(t.evidence_docids))
        if not g or len(neg) < cfg["n_distractors"]:
            log.append(_row("question", qid, "", "excluded",
                            f"only {len(g)} gold and {len(neg)} negative documents pass screening"))
            continue
        random.Random(f"{cfg['seed']}:{qid}:gold").shuffle(g)
        gold[qid] = {"gold": g, "dropped": dropped}
        order.append(qid)
    random.Random(cfg["seed"]).shuffle(order)
    if len(order) < cfg["n_questions"]:
        raise ValueError("not enough eligible questions")
    return order, gold, log


def build_sample(tasks: dict[str, bm.TaskRecord], negatives: dict[str, list[str]], docs: dict[str, Doc],
                 cfg: dict, hits: dict[str, list[str]], replacements: list[dict] = ()) -> tuple[dict, list[dict]]:
    """The manifest and the sampling log: a pure function of the data, config, saved search results, and replacements.

    hits: query_id -> docids in rank order.
    """
    order, gold, log = question_order(tasks, negatives, docs, cfg)
    cand: dict[str, dict] = {}

    def note(*args):
        log.append(_row(*args))

    chosen: dict[str, dict] = {}      # query_id -> {"gold": id, "distractors": [ids], "used": set}
    reserve = list(order)

    def add_question(reason):
        qid = reserve.pop(0)
        if qid not in hits:
            raise ValueError(f"no search results for question {qid}; run: search --question {qid}")
        t = tasks[qid]
        ranked, dropped = screen(hits[qid], docs, cfg["min_words"], set(t.gold_docids) | set(t.evidence_docids))
        if len(ranked) < cfg["n_distractors"]:
            raise ValueError(f"question {qid}: too few usable search results")
        cand[qid] = {"gold": gold[qid]["gold"], "distractor": ranked}
        top = ranked[:cfg["n_distractors"]]
        chosen[qid] = {"gold": cand[qid]["gold"][0], "distractors": top, "used": {cand[qid]["gold"][0], *top}}
        for d, why in gold[qid]["dropped"] + dropped:
            note("document", qid, d, "excluded", why)
        note("question", qid, "", "selected", reason)

    for _ in range(cfg["n_questions"]):
        add_question("sample")
    for r in replacements:
        qid, old = r["query_id"], r["docid"]
        if r["reason"] not in REASONS:
            raise ValueError(f"replacement reason must be one of {REASONS}")
        q = chosen.get(qid)
        if q is None or old not in (q["gold"], *q["distractors"]):
            raise ValueError(f"document {old} is not in the current sample for question {qid}")
        role = "gold" if old == q["gold"] else "distractor"
        new = next((d for d in cand[qid][role] if d not in q["used"]), None)
        if new is None:
            note("document", qid, old, "removed", f"{r['reason']}; no {role} candidates left")
            del chosen[qid]
            note("question", qid, "", "dropped", f"no {role} candidates left")
            add_question(f"replaces question {qid}")
            continue
        q["used"].add(new)
        if role == "gold":
            q["gold"] = new
        else:
            q["distractors"][q["distractors"].index(old)] = new
        note("document", qid, old, f"replaced by {new}", r["reason"])

    manifest = {
        "seed": cfg["seed"], "min_words": cfg["min_words"],
        "n_eligible": len(order), "eligible_sha256": sha(",".join(sorted(order, key=int))),
        "procedure": "questions: eligible IDs sorted as integers, random.Random(seed).shuffle, first n_questions; "
                     "gold: IDs sorted as integers, random.Random('seed:query_id:gold').shuffle, first; "
                     "distractors: highest-ranked search results that are not gold or evidence and pass screening",
        "questions": [{
            "query_id": qid, "question_sha256": sha(tasks[qid].question),
            "gold": q["gold"], "distractors": q["distractors"],
            "documents": {d: {"sha256": sha(docs[d].text), "words": words(docs[d].text),
                              "search_rank": hits[qid].index(d) + 1 if d in hits[qid] else None,
                              "annotated_negative": d in negatives.get(qid, [])}
                          for d in (q["gold"], *q["distractors"])},
            "gold_order": cand[qid]["gold"], "distractor_order": cand[qid]["distractor"],
        } for qid, q in chosen.items()],
        "reserve_questions": reserve,
    }
    return manifest, log


def search_questions(qids: list[str], tasks: dict, saved: dict, backend_factory, cfg: dict, scfg: dict,
                     dry_run: bool = False) -> dict:
    """Search the full corpus with each question's text. Saved questions are never searched again."""
    ecfg = cfg["retrieval"]["query_embedding"]
    todo = [q for q in qids if q not in saved]
    # at most one token per UTF-8 byte, so this is an upper bound
    n_bytes = sum(len((ecfg["task_prefix"] + tasks[q].question).encode("utf-8")) for q in todo)
    bound = n_bytes * ecfg["price_per_m_tokens"] / 1e6
    report = {"calls": len(todo), "max_cost_usd": round(bound, 8), "cap_usd": scfg["search"]["cost_cap_usd"]}
    if bound > scfg["search"]["cost_cap_usd"]:
        raise SystemExit(f"stopped: estimate is over the cap: {report}")
    if dry_run or not todo:
        return report
    backend = backend_factory()
    for q in todo:
        found = backend.search(tasks[q].question, scfg["search"]["depth"])
        saved[q] = {"index_version": backend.index_version, "usage": backend.last_usage,
                    "hits": [{"docid": h["docid"], "score": round(h["score"], 6)} for h in found]}
    report["cost_usd"] = sum((saved[q]["usage"] or {}).get("embedding_cost_usd", 0) for q in todo)
    return report


def read_search(out: Path = OUT) -> dict:
    path = out / "search.json"
    return json.loads(path.read_text()) if path.exists() else {}


def ranked_ids(saved: dict) -> dict[str, list[str]]:
    return {q: [h["docid"] for h in r["hits"]] for q, r in saved.items()}


def read_replacements(out: Path = OUT) -> list[dict]:
    path = out / "replacements.csv"
    return list(csv.DictReader(path.open(newline=""))) if path.exists() else []


def _write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def write_sample(tasks, negatives, docs, cfg, hits, replacements, out: Path = OUT,
                 versions: dict | None = None) -> dict:
    manifest, log = build_sample(tasks, negatives, docs, cfg, hits, replacements)
    manifest = {"versions": versions or {}, **manifest}
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    _write_csv(out / "sampling_log.csv", log, ["level", "query_id", "docid", "action", "reason"])
    return manifest


# --------------------------------------------------------------------------- #
# Check A (spec 05, items 3 and 7-9)
# --------------------------------------------------------------------------- #

def content_flags(text: str) -> list[str]:
    """Prompts for the reviewer. A flag never removes a document."""
    b = body(text)
    head = b[:6000]
    lines = [s for line in b.split("\n") if len(s := line.strip()) > 20]
    flags = []
    if head and sum(c.isalpha() for c in head) / len(head) < 0.5:
        flags.append("few letters")
    if head.count("�") > len(head) / 1000 or re.search(r"\(cid:\d+\)", head):
        flags.append("garbled characters")
    if len(lines) >= 10 and len(set(lines)) / len(lines) < 0.5:
        flags.append("repeated lines")
    if re.search(r"enable javascript|access denied|captcha|page not found|404 not found|verify you are human",
                 " ".join(b.split()[:150]), re.I):
        flags.append("error or access page")
    return flags


def near_duplicates(texts: dict[str, str], threshold: float = 0.6) -> list[tuple[str, str]]:
    """Pairs where most 5-word sequences of the shorter document also occur in the other."""
    grams = {}
    for d, t in texts.items():
        w = body(t).lower().split()
        grams[d] = {tuple(w[i:i + 5]) for i in range(len(w) - 4)}
    ids = list(texts)
    return [(a, b) for i, a in enumerate(ids) for b in ids[i + 1:]
            if grams[a] and grams[b] and len(grams[a] & grams[b]) / min(len(grams[a]), len(grams[b])) >= threshold]


def contains_answer(text: str, answer: str) -> bool:
    a = " ".join(answer.lower().split())
    return len(a) >= 4 and a in " ".join(text.lower().split())


def sheet(n: int, q: dict, task: bm.TaskRecord, docs: dict[str, Doc], drafts: dict) -> str:
    ids = [q["gold"], *q["distractors"]]
    dup = near_duplicates({d: docs[d].text for d in ids})
    out = [f"# Check A · {n} of 10 · question {task.query_id}", "",
           "Local file: do not commit or share. Mark one label per document with `[x]`; notes are optional.", "",
           "**Question**", "", task.question, "", f"**Reference answer:** {task.answer}", ""]
    if drafts.get("overview"):
        out += [f"**What the question requires (draft):** {drafts['overview'].strip()}", ""]
    for d in ids:
        info = q["documents"][d]
        role = "annotated gold" if d == q["gold"] else \
            "distractor (annotated negative)" if info["annotated_negative"] else "distractor (no annotation)"
        flags = content_flags(docs[d].text)
        if d != q["gold"] and contains_answer(docs[d].text, task.answer):
            flags.append("distractor contains the answer string")
        flags += [f"overlaps document {b if a == d else a}" for a, b in dup if d in (a, b)]
        reason = (drafts.get("documents") or {}).get(d, "(not drafted yet)").strip()
        out += ["---", "", f"## Document {d} · {role}", "",
                f"- Search rank: {info['search_rank'] or 'not in the top 100'}", f"- URL: {docs[d].url}",
                f"- Full text: [{d}.txt](docs/{d}.txt) ({words(docs[d].text):,} words)",
                f"- Automatic flags: {', '.join(flags) or 'none'}", "",
                f"**Draft reason (Claude, unreviewed):** {reason}", "", "Your label:", "",
                *[f"- [ ] {label}" for label in LABELS], "", "Notes:", ""]
    return "\n".join(out)


def parse_sheet(text: str) -> dict[str, dict]:
    """docid -> {"label": one label or None, "notes": str}. More than one mark is an error."""
    found = {}
    for part in re.split(r"(?m)^## Document ", text)[1:]:
        docid = part.split(" ", 1)[0]
        marks = [label for label in LABELS if re.search(rf"(?m)^- \[[xX]\] {re.escape(label)}\s*$", part)]
        if len(marks) > 1:
            raise ValueError(f"document {docid}: more than one label is marked")
        notes = part.rsplit("\nNotes:", 1)[-1].split("\n---", 1)[0].strip() if "\nNotes:" in part else ""
        found[docid] = {"label": marks[0] if marks else None, "notes": notes}
    return found


def write_sheets(manifest: dict, tasks: dict, docs: dict[str, Doc], out: Path = OUT) -> tuple[int, int]:
    """(written, kept). A sheet with any label or note is never overwritten while its documents are unchanged."""
    review = out / "review"
    (review / "docs").mkdir(parents=True, exist_ok=True)
    path = review / "drafts.yaml"
    drafts = yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else {}
    written = kept = 0
    for n, q in enumerate(manifest["questions"], 1):
        ids = [q["gold"], *q["distractors"]]
        p = review / f"check_a_{q['query_id']}.md"
        if p.exists():
            old = parse_sheet(p.read_text(encoding="utf-8"))
            if any(v["label"] or v["notes"] for v in old.values()):
                if list(old) == ids:
                    kept += 1
                    continue
                p.rename(p.with_suffix(f".{time.strftime('%Y%m%d-%H%M%S')}.old"))
        for d in ids:
            (review / "docs" / f"{d}.txt").write_text(docs[d].text, encoding="utf-8")
        p.write_text(sheet(n, q, tasks[q["query_id"]], docs, (drafts or {}).get(q["query_id"], {})), encoding="utf-8")
        written += 1
    return written, kept


def collect_labels(manifest: dict, out: Path = OUT) -> tuple[list[dict], list[str]]:
    """Reviewed labels, and the problems that still block Check A. Notes stay local: they may quote documents."""
    rows, problems = [], []
    for q in manifest["questions"]:
        qid, ids = q["query_id"], [q["gold"], *q["distractors"]]
        p = out / "review" / f"check_a_{qid}.md"
        got = parse_sheet(p.read_text(encoding="utf-8")) if p.exists() else {}
        if list(got) != ids:
            problems.append(f"question {qid}: the sheet is missing or does not match the manifest")
            continue
        for d in ids:
            if got[d]["label"] is None:
                problems.append(f"question {qid}, document {d}: no label")
            rows.append({"query_id": qid, "docid": d, "role": "gold" if d == q["gold"] else "distractor",
                         "label": got[d]["label"] or ""})
    return rows, problems


# --------------------------------------------------------------------------- #
# Previews and Check B (spec 05, items 10-16)
# --------------------------------------------------------------------------- #

def title_of(text: str) -> str | None:
    header = text[:len(text) - len(body(text))]
    m = re.search(r"(?m)^title:[ \t]*(.+?)[ \t]*$", header)
    return m.group(1).strip("\"'") or None if m else None


def snippet(text: str) -> str:
    """First 150 words of the body, at most 1,200 characters. Markdown links and images keep only their text;
    empty table cells and lines that hold only table or rule characters are dropped."""
    t = re.sub(r"(?m)^[ \t|:=-]*$", "", body(text))
    t = re.sub(r"(?:\|\s*){2,}", "| ", t)
    for pattern in (r"!\[([^\]]*)\]", r"\[([^\]]*)\]"):                      # images first: they can sit inside links
        t = re.sub(pattern + r"\((?:[^()\s]|\([^()\s]*\))*(?:\s+\"[^\"]*\")?\)", r"\1", t)
    return " ".join(t.split()[:SNIPPET_WORDS])[:SNIPPET_CHARS].rstrip()


def build_previews(docs: dict[str, Doc]) -> dict[str, dict]:
    """Title, URL, and snippet for one question's documents. Receives text and URL only, never a label or the answer."""
    titles = {d: title_of(x.text) for d, x in docs.items()}
    show = all(titles.values())
    return {d: {"title": titles[d] if show else None, "url": x.url, "snippet": snippet(x.text)} for d, x in docs.items()}


def user_message(question: str, previews: list[dict]) -> str:
    parts = [f"Question: {question}"]
    for letter, p in zip("ABCDE", previews):
        title = [f"Title: {p['title']}"] if p["title"] else []
        parts.append("\n".join([f"Candidate {letter}", *title, f"URL: {p['url']}", f"Snippet: {p['snippet']}"]))
    return "\n\n".join(parts)


def display_orders(docids: list[str], seed: int, qid: str) -> list[list[str]]:
    """Seeded display orders in which no document has the same position twice."""
    rng, ids, orders = random.Random(f"{seed}:{qid}:display"), sorted(docids, key=int), []
    while len(orders) < N_ORDERS:
        o = rng.sample(ids, len(ids))
        if all(a != b for prev in orders for a, b in zip(prev, o)):
            orders.append(o)
    return orders


def build_inputs(manifest: dict, questions: dict[str, str], docs: dict[str, Doc]) -> list[dict]:
    """The 30 planned calls. `docids` is the evaluator's key: the model gets only `system` and `user`."""
    rows = []
    for q in manifest["questions"]:
        qid, ids = q["query_id"], sorted([q["gold"], *q["distractors"]], key=int)
        previews = build_previews({d: docs[d] for d in ids})
        for k, order in enumerate(display_orders(ids, manifest["seed"], qid), 1):
            rows.append({"call_id": f"{qid}-{k}", "query_id": qid, "order": k, "docids": order,
                         "system": SYSTEM, "user": user_message(questions[qid], [previews[d] for d in order])})
    return rows


def inputs_sha(rows: list[dict]) -> str:
    return sha(json.dumps(rows, sort_keys=True, ensure_ascii=False))


STOP = set("the and for that this with was were are has have had his her its their they who what which where when how "
           "from into about after all one two also not but you your our out can did does been between during".split())


def content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[^\W_]+", text.lower()) if len(w) > 2 and w not in STOP}


def preview_features(question: str, docs: dict[str, Doc]) -> dict[str, dict]:
    """Computed features (items 12 and 14). Lengths are in words."""
    out = {}
    for d, p in build_previews(docs).items():
        n, title = words(docs[d].text), p["title"] or ""
        out[d] = {"doc_words": n, "snippet_words": len(p["snippet"].split()), "snippet_chars": len(p["snippet"]),
                  "truncated": n > len(p["snippet"].split()), "cut_at_char_limit": len(p["snippet"]) >= SNIPPET_CHARS - 1,
                  "title_in_header": title_of(docs[d].text) is not None, "title_shown": bool(title),
                  "title_overlap": len(content_words(title) & content_words(question)) if title else ""}
    return out


def url_patterns(url: str) -> list[str]:
    tests = {"Wikipedia": r"wikipedia\.org", "http only": r"^http:", "date in URL": r"/(?:19|20)\d\d[/-]\d\d",
             "percent-encoded": r"%[0-9A-Fa-f]{2}", "long number in URL": r"\d{5,}", "query string": r"\?"}
    return [name for name, pattern in tests.items() if re.search(pattern, url)]


def gold_alignment(rows: list[dict]) -> list[dict]:
    """How often each visible feature value occurs in gold and in distractors. `perfect`: all gold, no distractor."""
    count: dict[tuple, dict] = {}
    for r in rows:
        values = [("source type", r["source_type"]), ("familiarity", r["familiarity"]), ("opening", r["opening"]),
                  ("answer cue", r["answer_cue"]), ("informativeness", r["informativeness"]),
                  ("header title", "present" if r["title_in_header"] else "missing"),
                  *(("URL pattern", u) for u in url_patterns(r["url"]))]
        for v in values:
            count.setdefault(v, {"gold": 0, "distractor": 0})[r["role"]] += 1
    n_gold = sum(r["role"] == "gold" for r in rows)
    return [{"feature": f, "value": v, **c, "perfect": c["gold"] == n_gold and c["distractor"] == 0}
            for (f, v), c in sorted(count.items())]


def approved_labels(manifest: dict, out: Path = OUT) -> dict[tuple[str, str], str]:
    """Check A labels. Stops unless every document in the current sample has one."""
    path = out / "labels_a.csv"
    rows = list(csv.DictReader(path.open(newline=""))) if path.exists() else []
    got = {(r["query_id"], r["docid"]): r["label"] for r in rows}
    want = {(q["query_id"], d) for q in manifest["questions"] for d in (q["gold"], *q["distractors"])}
    if set(got) != want or not all(label in LABELS for label in got.values()):
        raise SystemExit("Check A is not finished for this sample; run: labels")
    return got


def feature_rows(manifest: dict, tasks: dict, docs: dict[str, Doc], out: Path = OUT) -> list[dict]:
    """One row per document: role, label, computed and judged features. `url` and `why` stay local."""
    labels, rows = approved_labels(manifest, out), []
    path = out / "review" / "drafts_b.yaml"
    drafts = (yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else {}) or {}
    for q in manifest["questions"]:
        qid, ids = q["query_id"], [q["gold"], *q["distractors"]]
        computed = preview_features(tasks[qid].question, {d: docs[d] for d in ids})
        for d in ids:
            judged = drafts.get(qid, {}).get(d, {})
            for name, allowed in JUDGED.items():
                if judged and judged.get(name) not in allowed:
                    raise ValueError(f"question {qid}, document {d}: {name} must be one of {allowed}")
            rows.append({"query_id": qid, "docid": d, "role": "gold" if d == q["gold"] else "distractor",
                         "label": labels[qid, d], **computed[d], **{n: judged.get(n, "") for n in JUDGED},
                         "why": judged.get("why", "(not drafted yet)"), "url": docs[d].url})
    return rows


def sheet_b(n: int, task: bm.TaskRecord, rows: list[dict], inputs: list[dict], notes_a: dict, digest: str) -> str:
    qid = task.query_id
    out = [f"# Check B · {n} of 10 · question {qid}", "",
           "Evaluator only: the model never sees this sheet. Local file: do not commit or share.", "",
           f"**Question:** {task.question}", "", f"**Reference answer:** {task.answer}", "", "**Exact model inputs:** "
           + " · ".join(f"[order {r['order']}](inputs/{r['call_id']}.txt)" for r in inputs), "",
           "| Document | Role | " + " | ".join(f"Order {r['order']}" for r in inputs) + " |", "|---" * 5 + "|"]
    out += [f"| {r['docid']} | {r['role']} | " + " | ".join("ABCDE"[i["docids"].index(r["docid"])] for i in inputs) + " |"
            for r in rows]
    for r in rows:
        title = "shown" if r["title_shown"] else "omitted (one of the five has none)" if r["title_in_header"] else "missing"
        flags = ["cut at the character limit"] * r["cut_at_char_limit"] + ["whole document visible"] * (not r["truncated"])
        out += ["", "---", "", f"## Document {r['docid']} · {r['role']}", "", f"- **Usefulness (full text, Check A):** "
                f"{r['label']}. {' '.join(notes_a.get(r['docid'], '').split())}".rstrip(),
                f"- **Preview informativeness (draft):** {r['informativeness'] or '?'}. {r['why']}",
                f"- Answer cue: {r['answer_cue'] or '?'} · Source: {r['source_type'] or '?'}, familiarity "
                f"{r['familiarity'] or '?'} · Opening: {r['opening'] or '?'}",
                f"- Title {title}, words shared with the question: {r['title_overlap'] if r['title_shown'] else 'n/a'} · Snippet "
                f"{r['snippet_words']} of {r['doc_words']:,} words, {r['snippet_chars']:,} characters"
                + "".join(f" · {f}" for f in flags), f"- URL: {r['url']}"]
    return "\n".join(out + ["", "---", "", "## Your decision", "", "- [ ] approved", "- [ ] needs changes", "", "Notes:", "",
                            f"<!-- inputs {digest} -->", ""])


def sheet_digest(inputs: list[dict], rows: list[dict]) -> str:
    """What an approval covers: this question's inputs and features. An older approval does not carry over."""
    return sha(json.dumps([inputs, rows], sort_keys=True, ensure_ascii=False))[:16]


def write_previews(manifest: dict, tasks: dict, docs: dict[str, Doc], out: Path = OUT) -> tuple[list[dict], list[dict]]:
    """Model inputs (local), their hashes (committed), and the Check B sheets (local)."""
    rows = feature_rows(manifest, tasks, docs, out)
    inputs = build_inputs(manifest, {q: t.question for q, t in tasks.items()}, docs)
    review = out / "review"
    (review / "inputs").mkdir(parents=True, exist_ok=True)
    (review / "inputs.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in inputs), encoding="utf-8")
    for r in inputs:
        (review / "inputs" / f"{r['call_id']}.txt").write_text(f"[system]\n{r['system']}\n\n[user]\n{r['user']}\n", encoding="utf-8")
    (out / "inputs_manifest.json").write_text(json.dumps({
        "inputs_sha256": inputs_sha(inputs),
        "calls": [{"call_id": r["call_id"], "docids": r["docids"], "user_sha256": sha(r["user"])} for r in inputs]}, indent=1) + "\n")
    for n, q in enumerate(manifest["questions"], 1):
        qid = q["query_id"]
        mine, calls = [r for r in rows if r["query_id"] == qid], [r for r in inputs if r["query_id"] == qid]
        digest, p, a = sheet_digest(calls, mine), review / f"check_b_{qid}.md", review / f"check_a_{qid}.md"
        if p.exists():
            old = p.read_text(encoding="utf-8")
            if digest in old:
                continue
            if "- [x]" in old.lower():
                p.rename(p.with_suffix(f".{time.strftime('%Y%m%d-%H%M%S')}.old"))
        notes = {d: v["notes"] for d, v in parse_sheet(a.read_text(encoding="utf-8")).items()} if a.exists() else {}
        p.write_text(sheet_b(n, tasks[qid], mine, calls, notes, digest), encoding="utf-8")
    return inputs, rows


def check_b_problems(manifest: dict, inputs: list[dict], rows: list[dict], out: Path = OUT) -> list[str]:
    problems = []
    for q in manifest["questions"]:
        qid = q["query_id"]
        mine, calls = [r for r in rows if r["query_id"] == qid], [r for r in inputs if r["query_id"] == qid]
        p = out / "review" / f"check_b_{qid}.md"
        text = p.read_text(encoding="utf-8") if p.exists() else ""
        if not all(r[name] for r in mine for name in JUDGED):
            problems.append(f"question {qid}: some features are not filled in")
        if sheet_digest(calls, mine) not in text:
            problems.append(f"question {qid}: the sheet is missing or out of date; run: previews")
        elif not re.search(r"(?m)^- \[[xX]\] approved\s*$", text) or re.search(r"(?m)^- \[[xX]\] needs changes", text):
            problems.append(f"question {qid}: not approved")
    return problems


# --------------------------------------------------------------------------- #
# Run (spec 05, items 17-21)
# --------------------------------------------------------------------------- #

def parse_choice(text: str) -> tuple[str | None, str | None]:
    """(letter, None) or (None, reason). Fixed before the run; a failure is kept, never rerun.

    A line that holds only an ID is the returned ID. Without such a line, the reply must name exactly one
    candidate, as "Candidate X" or as a bold letter. A bare "A" inside a sentence is never read as an ID.
    """
    if not text.strip():
        return None, "empty reply"
    label = r"(?:(?:selected|chosen|final|my)\s+)*(?:(?:candidate|answer|choice|selection)\s*)*(?:id)?\s*(?:is)?\s*[:\-]?\s*"
    lines = [re.sub(r"[*_`#()\[\]\"'$]", "", line).strip() for line in text.splitlines()]
    alone = {m.group(1) for line in lines if (m := re.fullmatch(rf"(?i:{label}{label})([A-E])[.:]?", line))}
    named = set(re.findall(r"(?i:candidate(?:\s+id)?)\s*[:\-]?\s*[*_`]*([A-E])\b", text)) | set(re.findall(r"\*\*([A-E])\*\*", text))
    found = alone or named
    if len(found) == 1:
        return found.pop(), None
    return None, f"names {len(found)} candidates: {', '.join(sorted(found))}" if found else "no candidate ID"


def approved_inputs(manifest: dict, tasks: dict, docs: dict[str, Doc], scfg: dict, out: Path = OUT) -> list[dict]:
    """The 30 inputs, rebuilt from the data. Stops unless they are exactly the ones approved at Check B."""
    approved_labels(manifest, out)
    rows = build_inputs(manifest, {q: t.question for q, t in tasks.items()}, docs)
    if not scfg.get("inputs_sha256"):
        raise SystemExit("Check B is not approved: inputs_sha256 is empty in configs/selection.yaml")
    if inputs_sha(rows) != scfg["inputs_sha256"]:
        raise SystemExit("the inputs are not the ones approved at Check B; nothing was run")
    if not (out / "preview_features.csv").exists():
        raise SystemExit("the preview features must be recorded before any model runs; run: freeze")
    return rows


def call_bound(row: dict, mcfg: dict) -> float:
    """Upper bound for one call: at most one token per UTF-8 byte (plus a margin), and the full output limit."""
    n = len((row["system"] + row["user"]).encode("utf-8")) + 500
    price = mcfg["price"]
    return (n * max(price["input"], price.get("cache_write", 0)) + mcfg["max_output_tokens"] * price["output"]) / 1e6


def read_attempts(call_id: str, run: Path = RUN) -> list[dict]:
    """One dict per attempt: the start event, updated with the end event if there is one."""
    out = []
    for p in sorted((run / call_id).glob("attempt-*.jsonl"), key=lambda p: int(p.stem.split("-")[1])):
        events = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines()]
        out.append({**events[0], **(events[1] if len(events) > 1 else {"status": "interrupted"})})
    return out


def run_plan(rows: list[dict], mcfg: dict, rcfg: dict, run: Path = RUN) -> dict:
    tried = {r["call_id"]: read_attempts(r["call_id"], run) for r in rows}
    todo = [r for r in rows if not any(a["status"] == "ok" for a in tried[r["call_id"]])]
    # an interrupted attempt may have been billed, so it counts at its upper bound
    spent = sum(a.get("cost_usd", call_bound(r, mcfg) if a["status"] == "interrupted" else 0.0)
                for r in rows for a in tried[r["call_id"]])
    price = mcfg["price"]
    estimate = sum(len((r["system"] + r["user"]).encode("utf-8")) / 3.5 * price.get("cache_write", price["input"])
                   + rcfg["expected_output_tokens"] * price["output"] for r in todo) / 1e6
    return {"planned": len(rows), "done": len(rows) - len(todo), "todo": todo, "spent_usd": round(spent, 6),
            "estimated_usd": round(estimate, 4), "max_usd": round(sum(call_bound(r, mcfg) for r in todo), 4),
            "cap_usd": rcfg["cost_cap_usd"]}


def run_calls(rows: list[dict], mcfg: dict, rcfg: dict, run: Path = RUN, meta: dict | None = None,
              already: float = 0.0) -> dict:
    """One call per input, each in a new conversation without tools. Finished calls are never repeated.

    already: what the other models have spent under the same cap.
    """
    from src import models

    plan, errors = run_plan(rows, mcfg, rcfg, run), 0
    for r in plan["todo"]:
        spent = already + run_plan(rows, mcfg, rcfg, run)["spent_usd"]
        if spent + call_bound(r, mcfg) > rcfg["cost_cap_usd"]:
            raise SystemExit(f"stopped before {r['call_id']}: ${spent:.4f} spent, the next call could cross the cap")
        folder = run / r["call_id"]
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"attempt-{len(list(folder.glob('attempt-*.jsonl'))) + 1}.jsonl"
        key = dict(zip("ABCDE", r["docids"]))
        start = {**r, "attempt": int(path.stem.split("-")[1]), "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                 "candidates": key, "user_sha256": sha(r["user"]), "requested_model": mcfg["model_id"],
                 "reasoning": mcfg["reasoning"], "max_output_tokens": mcfg["max_output_tokens"], "tools": [], **(meta or {})}
        with path.open("x", encoding="utf-8") as f:                 # "x": an existing attempt is never overwritten
            f.write(json.dumps(start, ensure_ascii=False) + "\n")
            f.flush()
            try:
                conv = models.open_conversation(mcfg, r["system"])
                conv.add_user(r["user"])
                resp = conv.step([])
            except Exception as e:                                  # not a study failure: logged, rerun later
                f.write(json.dumps({"status": "api_error", "error": f"{type(e).__name__}: {e}"[:2000]}) + "\n")
                errors += 1
                if errors >= 3:
                    raise SystemExit("stopped after 3 API errors in a row") from e
                continue
            errors, ok = 0, models.served_matches(mcfg["model_id"], resp.model_id)
            letter, problem = parse_choice(resp.text)
            f.write(json.dumps({
                "status": "ok" if ok else "wrong_model", "served_model": resp.model_id, "request": resp.request,
                "response": resp.text, "reasoning_summary": resp.reasoning_summary, "stop_reason": resp.stop_reason,
                "choice": letter, "chosen_docid": key.get(letter), "parse_problem": problem, "usage": resp.usage,
                "cost_usd": resp.cost_usd, "latency_ms": round(resp.latency_ms)}, ensure_ascii=False) + "\n")
        if not ok:
            raise SystemExit(f"stopped: asked for {mcfg['model_id']}, got {resp.model_id}")
        print(f"{r['call_id']}: {letter or 'PARSE FAILURE (' + problem + ')'}  ${resp.cost_usd:.5f}", flush=True)
    return {k: v for k, v in run_plan(rows, mcfg, rcfg, run).items() if k in ("planned", "done", "spent_usd", "cap_usd")}


def verify_run(rows: list[dict], mcfg: dict, rcfg: dict, run: Path = RUN) -> tuple[dict, list[str]]:
    """(summary, problems). Parse failures are results, so they are counted but are not problems."""
    from src.models import served_matches

    problems, good = [], []
    for r in rows:
        ok = [a for a in read_attempts(r["call_id"], run) if a["status"] == "ok"]
        if len(ok) != 1:
            problems.append(f"{r['call_id']}: {len(ok)} finished calls instead of 1")
            continue
        a = ok[0]
        good.append(a)
        if any(a[k] != r[k] for k in ("system", "user", "docids")):
            problems.append(f"{r['call_id']}: the logged input is not the approved one")
        if a["tools"] or not served_matches(mcfg["model_id"], a["served_model"]):
            problems.append(f"{r['call_id']}: wrong model or tools")
        if (a["choice"], a["parse_problem"]) != parse_choice(a["response"]) or a["chosen_docid"] != a["candidates"].get(a["choice"]):
            problems.append(f"{r['call_id']}: the parsed choice does not match the raw reply")
    if extra := {p.parent.name for p in run.glob("*/attempt-*.jsonl")} - {r["call_id"] for r in rows}:
        problems.append(f"unplanned calls: {sorted(extra)}")
    spent = run_plan(rows, mcfg, rcfg, run)["spent_usd"]
    if spent > rcfg["cost_cap_usd"]:
        problems.append("over the cost cap")
    return {"finished": len(good), "parse_failures": sum(a["choice"] is None for a in good), "spent_usd": spent,
            "other_attempts": sum(len(read_attempts(r["call_id"], run)) for r in rows) - len(good)}, problems


# --------------------------------------------------------------------------- #
# Analysis (spec 05, items 22-25). One call per order: a change of choice is not proof of an order effect.
# --------------------------------------------------------------------------- #

FEATURES = ("source_type", "familiarity", "answer_cue", "informativeness", "opening")


def selection_pattern(choices: list[str | None]) -> str:
    if len(choices) != N_ORDERS or None in choices:
        return "incomplete"
    return "stable" if len(set(choices)) == 1 else "variable across orders"


def analyze(calls: dict[str, list[dict]], features: list[dict]) -> tuple[list[dict], dict]:
    """calls: model -> finished calls. features: rows of preview_features.csv. Returns (table rows, summary)."""
    feat = {(f["query_id"], f["docid"]): f for f in features}
    by_question: dict[str, list[dict]] = {}
    for f in features:
        by_question.setdefault(f["query_id"], []).append(f)
    n_q, table, summary = len(by_question), [], {}
    for model, found in calls.items():
        mine = []
        for qid, docs in by_question.items():
            got = sorted((c for c in found if c["query_id"] == qid), key=lambda c: c["order"])
            picks = [c["chosen_docid"] for c in got]
            pattern = selection_pattern(picks)
            gold = next(d for d in docs if d["role"] == "gold")
            f = feat[qid, picks[0]] if pattern == "stable" else {}
            mine.append({"model": model, "query_id": qid, "gold": gold["docid"], "gold_informativeness": gold["informativeness"],
                         "gold_answer_cue": gold["answer_cue"], **{f"order_{i}": (picks[i - 1] if len(picks) >= i else None) or ""
                                                                   for i in range(1, N_ORDERS + 1)},
                         "labels": " / ".join(feat[qid, d]["label"] if d else "none" for d in picks), "pattern": pattern,
                         "stable_label": f.get("label", ""), **{f"stable_{n}": f.get(n, "") for n in (*FEATURES, "title_overlap")}})
        table += mine
        valid = [(c["query_id"], c["chosen_docid"]) for c in found if c["chosen_docid"]]

        def share(test):
            """Share of valid picks that pass the test, next to the share a random choice would give."""
            chance = sum(sum(map(test, by_question[q])) / len(by_question[q]) for q, _ in valid)
            return {"picks": sum(test(feat[v]) for v in valid), "of": len(valid), "by_chance": round(chance, 1)}

        groups = {"gold preview strong": [r for r in mine if r["gold_informativeness"] == "strong"],
                  "gold preview partial hint": [r for r in mine if r["gold_informativeness"] != "strong"]}
        summary[model] = {
            "patterns": {k: sum(r["pattern"] == k for r in mine) for k in ("stable", "variable across orders", "incomplete")},
            "stable_by_label": {k: sum(r["stable_label"] == k for r in mine) for k in LABELS},
            "stable_gold": sum(r["pattern"] == "stable" and r["order_1"] == r["gold"] for r in mine), "questions": n_q,
            "by_group": {g: {"questions": len(rs), "stable gold": sum(r["pattern"] == "stable" and r["order_1"] == r["gold"] for r in rs),
                             **{f"stable {k}": sum(r["stable_label"] == k for r in rs) for k in LABELS},
                             "not stable": sum(r["pattern"] != "stable" for r in rs)} for g, rs in groups.items()},
            "picks_gold": share(lambda f: f["role"] == "gold"),
            "picks_by_label": {k: share(lambda f, k=k: f["label"] == k) for k in LABELS},
            "picks_by_position": {p: sum(c["choice"] == p for c in found) for p in "ABCDE"},
            "picks_by_feature": {n: {v: share(lambda f, n=n, v=v: f[n] == v) for v in sorted({f[n] for f in features})} for n in FEATURES},
        }
    same = {}
    for a in calls:
        for b in calls:
            if a < b:
                rows = [(x, y) for x in table for y in table if x["model"] == a and y["model"] == b and x["query_id"] == y["query_id"]
                        and x["pattern"] == y["pattern"] == "stable"]
                same[f"{a} and {b}"] = {"both stable": len(rows), "same document": sum(x["order_1"] == y["order_1"] for x, y in rows)}
    return table, {"models": summary, "agreement": same}


def with_hand_read(calls: dict[str, list[dict]], hand: list[dict]) -> dict[str, list[dict]]:
    """Added after the run: the same calls, with a person's reading where the fixed parsing rule found no choice.

    Reported beside the main result, never instead of it. A reply the rule could read cannot be changed.
    """
    read = {(h["model"], h["call_id"]): h["choice"] for h in hand}
    out = {m: [dict(c) for c in found] for m, found in calls.items()}
    for m, found in out.items():
        for c in found:
            if letter := read.pop((m, c["call_id"]), None):
                if c["choice"] or not c["response"].strip():
                    raise SystemExit(f"{m} {c['call_id']}: only a non-empty reply without a parsed choice can be read by hand")
                c.update(choice=letter, chosen_docid=c["candidates"][letter])
    if read:
        raise SystemExit(f"hand-read rows without a call: {sorted(read)}")
    return out


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("fetch-negatives", "sample", "sheets", "labels", "previews", "freeze", "verify-run", "pack", "analyze"):
        sub.add_parser(name)
    sp = sub.add_parser("search")
    sp.add_argument("--dry-run", action="store_true")
    sp.add_argument("--question", action="append", default=[], help="also search this reserve question")
    rn = sub.add_parser("run")
    rn.add_argument("--dry-run", action="store_true")
    rn.add_argument("--confirm-cost", type=float, help="the estimate shown by --dry-run; required for a paid run")
    rp = sub.add_parser("replace")
    rp.add_argument("--question", required=True)
    rp.add_argument("--doc", required=True)
    rp.add_argument("--reason", required=True, choices=REASONS)
    args = ap.parse_args(argv)

    if args.cmd == "fetch-negatives":
        print(f"{fetch_negatives()} questions -> {NEGATIVES}")
        return
    if args.cmd == "labels":
        rows, problems = collect_labels(json.loads((OUT / "manifest.json").read_text()))
        if problems:
            raise SystemExit("Check A is not finished:\n  " + "\n  ".join(problems))
        _write_csv(OUT / "labels_a.csv", rows, ["query_id", "docid", "role", "label"])
        print(f"{len(rows)} labels -> {OUT / 'labels_a.csv'}")
        return

    if args.cmd == "analyze":
        with (OUT / "preview_features.csv").open(newline="") as f:
            features = list(csv.DictReader(f))
        calls = {k: [a for d in sorted((RUN / k).iterdir()) for a in read_attempts(d.name, RUN / k) if a["status"] == "ok"]
                 for k in bm.load_config("selection")["run"]["models"] if (RUN / k).exists()}
        table, summary = analyze(calls, features)
        if (OUT / "hand_read.csv").exists():
            with (OUT / "hand_read.csv").open(newline="") as f:
                summary["with_hand_read"] = analyze(with_hand_read(calls, list(csv.DictReader(f))), features)[1]
        _write_csv(OUT / "selections.csv", table, list(table[0]))
        (OUT / "analysis.json").write_text(json.dumps(summary, indent=1) + "\n")
        print(json.dumps(summary, indent=1))
        return
    if args.cmd == "pack":
        from src.runner import pack

        print(f"{sum(pack(f'{RUN.name}/{k}') for k in bm.load_config('selection')['run']['models'])} files encrypted")
        return

    tasks, docs = bm.load_tasks(), load_docs()
    if args.cmd in ("run", "verify-run"):
        from src.models import load_model
        from src.runner import git_dirty

        scfg = bm.load_config("selection")
        rcfg, models = scfg["run"], {k: load_model(k) for k in scfg["run"]["models"]}
        rows = approved_inputs(json.loads((OUT / "manifest.json").read_text()), tasks, docs, scfg)
        if args.cmd == "verify-run":
            results = {k: verify_run(rows, m, rcfg, RUN / k) for k, m in models.items()}
            print(json.dumps({k: summary for k, (summary, _) in results.items()}, indent=1))
            problems = [f"{k} {p}" for k, (_, found) in results.items() for p in found]
            if sum(summary["spent_usd"] for summary, _ in results.values()) > rcfg["cost_cap_usd"]:
                problems.append("over the cost cap")
            raise SystemExit("\n".join(problems) if problems else 0)
        plans = {k: run_plan(rows, m, rcfg, RUN / k) for k, m in models.items()}
        estimate = sum(p["estimated_usd"] for p in plans.values())
        print(json.dumps({
            "models": {k: {"model_id": m["model_id"], "reasoning": m["reasoning"], "max_output_tokens": m["max_output_tokens"],
                           **{n: v for n, v in plans[k].items() if n not in ("todo", "cap_usd")}, "todo": len(plans[k]["todo"])}
                       for k, m in models.items()},
            "tools": [], "inputs_sha256": scfg["inputs_sha256"], "estimated_usd": round(estimate, 4),
            "cap_usd": rcfg["cost_cap_usd"], "output": str(RUN.relative_to(bm.ROOT)) + "/<model>/<call_id>/attempt-<n>.jsonl",
            "checks": {"Check A labels": "ok", "inputs match the Check B approval": "ok", "features recorded": "ok",
                       "src/ and configs/ committed": not git_dirty()}}, indent=1))
        if args.dry_run or not any(p["todo"] for p in plans.values()):
            return
        if git_dirty():
            raise SystemExit("src/ or configs/ has uncommitted changes; nothing was run")
        if args.confirm_cost is None or round(args.confirm_cost, 2) != round(estimate, 2):
            raise SystemExit(f"PAID RUN: add --confirm-cost {estimate:.2f} to proceed; nothing was run")
        bm.load_env()
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=bm.ROOT, capture_output=True, text=True).stdout.strip()
        for k, m in models.items():
            others = sum(run_plan(rows, o, rcfg, RUN / j)["spent_usd"] for j, o in models.items() if j != k)
            print(k, json.dumps(run_calls(rows, m, rcfg, RUN / k, already=others, meta={
                "model_key": k, "git_commit": commit, "inputs_sha256": scfg["inputs_sha256"]})), flush=True)
        return
    if args.cmd == "sheets":
        print("sheets written, kept:", write_sheets(json.loads((OUT / "manifest.json").read_text()), tasks, docs))
        return
    if args.cmd in ("previews", "freeze"):
        manifest = json.loads((OUT / "manifest.json").read_text())
        if args.cmd == "previews":
            inputs, rows = write_previews(manifest, tasks, docs)
            print(f"{len(inputs)} inputs, sha256 {inputs_sha(inputs)}")
            gold = {q["query_id"]: q["gold"] for q in manifest["questions"]}
            print("gold position:", {p: sum(r["docids"][i] == gold[r["query_id"]] for r in inputs) for i, p in enumerate("ABCDE")})
            print("\n".join(f"{a['feature']}: {a['value']}: gold {a['gold']}/10, distractors {a['distractor']}/40"
                            + (" <- PERFECTLY ALIGNED WITH GOLD" if a["perfect"] else "") for a in gold_alignment(rows)))
            return
        inputs, rows = build_inputs(manifest, {q: t.question for q, t in tasks.items()}, docs), feature_rows(manifest, tasks, docs)
        if problems := check_b_problems(manifest, inputs, rows):
            raise SystemExit("Check B is not finished:\n  " + "\n  ".join(problems))
        _write_csv(OUT / "preview_features.csv", [{k: v for k, v in r.items() if k not in ("url", "why")} for r in rows],
                   [k for k in rows[0] if k not in ("url", "why")])
        print(f"approved. Set in configs/selection.yaml: inputs_sha256: {inputs_sha(inputs)}")
        return
    negatives, scfg = load_negatives(), bm.load_config("selection")
    if args.cmd == "search":
        bm.load_env()
        cfg, saved = bm.load_config(), read_search()
        qids = question_order(tasks, negatives, docs, scfg)[0][:scfg["n_questions"]] + args.question
        before = len(saved)
        try:
            print(search_questions(qids, tasks, saved, lambda: bm.make_backend(cfg), cfg, scfg, args.dry_run))
        finally:                                    # keep results already paid for if a later call fails
            if len(saved) > before:
                (OUT / "search.json").write_text(json.dumps(saved, indent=1) + "\n")
        return
    replacements = read_replacements()
    if args.cmd == "replace":
        replacements.append({"query_id": args.question, "docid": args.doc, "reason": args.reason,
                             "date": time.strftime("%Y-%m-%d")})
    data = json.loads((bm.DATA / "manifest.json").read_text())
    versions = {k: {"repo": data[k]["repo"], "revision": data[k]["revision"]} for k in ("dataset", "corpus")}
    m = write_sample(tasks, negatives, docs, scfg, ranked_ids(read_search()), replacements, versions=versions)
    if args.cmd == "replace":                       # recorded only after the rebuild succeeded
        _write_csv(OUT / "replacements.csv", replacements, ["query_id", "docid", "reason", "date"])
    print(f"{m['n_eligible']} eligible; sample: {[q['query_id'] for q in m['questions']]}")


if __name__ == "__main__":
    main()
