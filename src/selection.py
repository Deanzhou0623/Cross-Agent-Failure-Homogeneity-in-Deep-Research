"""Document-selection pilot (spec 05): which of five document previews does one model open next?

Stage 1, sampling and Check A. Nothing here calls a model.

    python -m src.selection fetch-negatives   # negative_docs IDs -> data/negatives.jsonl (a few MB)
    python -m src.selection sample            # results/selection/manifest.json + sampling_log.csv
    python -m src.selection sheets            # Check A sheets in results/selection/review/ (local only)
    python -m src.selection replace --question Q --doc D --reason corrupted   # spec 05, item 9
    python -m src.selection labels            # reviewed sheets -> results/selection/labels_a.csv
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path

import yaml

from src import benchmark as bm

OUT = bm.ROOT / "results" / "selection"
NEGATIVES = bm.DATA / "negatives.jsonl"
LABELS = ("confirmed useful", "plausible near-miss", "clearly irrelevant", "ambiguous")
REASONS = ("unreadable", "corrupted", "boilerplate", "duplicate", "wrong_annotation")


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
    """(passing docids sorted as integers, [(docid, reason dropped)])."""
    kept, dropped, seen = [], [], set()
    for d in sorted(set(docids), key=int):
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


def candidates(task: bm.TaskRecord, negatives: list[str], docs: dict[str, Doc], cfg: dict) -> dict:
    """Seeded gold and negative orders for one question, and the documents that were dropped."""
    gold, dropped_g = screen(task.gold_docids, docs, cfg["min_words"])
    neg, dropped_n = screen(negatives, docs, cfg["min_words"], set(task.gold_docids) | set(task.evidence_docids))
    random.Random(f"{cfg['seed']}:{task.query_id}:gold").shuffle(gold)
    random.Random(f"{cfg['seed']}:{task.query_id}:negative").shuffle(neg)
    return {"gold": gold, "negative": neg, "dropped": dropped_g + dropped_n}


def build_sample(tasks: dict[str, bm.TaskRecord], negatives: dict[str, list[str]], docs: dict[str, Doc],
                 cfg: dict, replacements: list[dict] = ()) -> tuple[dict, list[dict]]:
    """The manifest and the sampling log: a pure function of the data, the config, and the replacement list."""
    log: list[dict] = []

    def note(level, qid, docid, action, reason):
        log.append({"level": level, "query_id": qid, "docid": docid, "action": action, "reason": reason})

    seen = {str(q): source for source, ids in cfg["exclude"].items() for q in ids}
    if missing := set(seen) - set(tasks):
        raise ValueError(f"excluded IDs not in the dataset: {sorted(missing)}")
    cand, eligible = {}, []
    for qid in sorted(tasks, key=int):
        if qid in seen:
            note("question", qid, "", "excluded", f"already seen: {seen[qid]}")
            continue
        c = cand[qid] = candidates(tasks[qid], negatives.get(qid, []), docs, cfg)
        if not c["gold"] or len(c["negative"]) < cfg["n_negatives"]:
            note("question", qid, "", "excluded",
                 f"only {len(c['gold'])} gold and {len(c['negative'])} negative documents pass screening")
            continue
        eligible.append(qid)
    order = list(eligible)
    random.Random(cfg["seed"]).shuffle(order)
    if len(order) < cfg["n_questions"]:
        raise ValueError("not enough eligible questions")

    chosen: dict[str, dict] = {}      # query_id -> {"gold": id, "negatives": [ids], "used": set}
    reserve = list(order)

    def add_question(reason):
        qid = reserve.pop(0)
        c = cand[qid]
        negs = c["negative"][:cfg["n_negatives"]]
        chosen[qid] = {"gold": c["gold"][0], "negatives": negs, "used": {c["gold"][0], *negs}}
        for d, why in c["dropped"]:
            note("document", qid, d, "excluded", why)
        note("question", qid, "", "selected", reason)

    for _ in range(cfg["n_questions"]):
        add_question("sample")
    for r in replacements:
        qid, old = r["query_id"], r["docid"]
        if r["reason"] not in REASONS:
            raise ValueError(f"replacement reason must be one of {REASONS}")
        q = chosen.get(qid)
        if q is None or old not in (q["gold"], *q["negatives"]):
            raise ValueError(f"document {old} is not in the current sample for question {qid}")
        role = "gold" if old == q["gold"] else "negative"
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
            q["negatives"][q["negatives"].index(old)] = new
        note("document", qid, old, f"replaced by {new}", r["reason"])

    manifest = {
        "seed": cfg["seed"], "min_words": cfg["min_words"],
        "n_excluded_already_seen": len(seen), "n_eligible": len(eligible),
        "eligible_sha256": sha(",".join(eligible)),
        "procedure": "eligible IDs sorted as integers, random.Random(seed).shuffle, first n_questions; documents "
                     "sorted as integers, shuffled with random.Random('seed:query_id:gold|negative')",
        "questions": [{
            "query_id": qid, "question_sha256": sha(tasks[qid].question),
            "gold": q["gold"], "negatives": q["negatives"],
            "documents": {d: {"sha256": sha(docs[d].text), "words": words(docs[d].text)}
                          for d in (q["gold"], *q["negatives"])},
            "gold_order": cand[qid]["gold"], "negative_order": cand[qid]["negative"],
        } for qid, q in chosen.items()],
        "reserve_questions": reserve,
    }
    return manifest, log


def read_replacements(out: Path = OUT) -> list[dict]:
    path = out / "replacements.csv"
    return list(csv.DictReader(path.open(newline=""))) if path.exists() else []


def _write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def write_sample(tasks, negatives, docs, cfg, replacements, out: Path = OUT, versions: dict | None = None) -> dict:
    manifest, log = build_sample(tasks, negatives, docs, cfg, replacements)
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
    ids = [q["gold"], *q["negatives"]]
    dup = near_duplicates({d: docs[d].text for d in ids})
    out = [f"# Check A · {n} of 10 · question {task.query_id}", "",
           "Local file: do not commit or share. Mark one label per document with `[x]`; notes are optional.", "",
           "**Question**", "", task.question, "", f"**Reference answer:** {task.answer}", ""]
    if drafts.get("overview"):
        out += [f"**What the question requires (draft):** {drafts['overview'].strip()}", ""]
    for d in ids:
        role = "gold" if d == q["gold"] else "negative"
        flags = content_flags(docs[d].text)
        if role == "negative" and contains_answer(docs[d].text, task.answer):
            flags.append("negative contains the answer string")
        flags += [f"overlaps document {b if a == d else a}" for a, b in dup if d in (a, b)]
        reason = (drafts.get("documents") or {}).get(d, "(not drafted yet)").strip()
        out += ["---", "", f"## Document {d} · annotated {role}", "",
                f"- URL: {docs[d].url}", f"- Full text: [{d}.txt](docs/{d}.txt) ({words(docs[d].text):,} words)",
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
        ids = [q["gold"], *q["negatives"]]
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
        qid, ids = q["query_id"], [q["gold"], *q["negatives"]]
        p = out / "review" / f"check_a_{qid}.md"
        got = parse_sheet(p.read_text(encoding="utf-8")) if p.exists() else {}
        if list(got) != ids:
            problems.append(f"question {qid}: the sheet is missing or does not match the manifest")
            continue
        for d in ids:
            if got[d]["label"] is None:
                problems.append(f"question {qid}, document {d}: no label")
            rows.append({"query_id": qid, "docid": d, "annotation": "gold" if d == q["gold"] else "negative",
                         "label": got[d]["label"] or ""})
    return rows, problems


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("fetch-negatives", "sample", "sheets", "labels"):
        sub.add_parser(name)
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
        _write_csv(OUT / "labels_a.csv", rows, ["query_id", "docid", "annotation", "label"])
        print(f"{len(rows)} labels -> {OUT / 'labels_a.csv'}")
        return

    tasks, docs = bm.load_tasks(), load_docs()
    if args.cmd == "sheets":
        print("sheets written, kept:", write_sheets(json.loads((OUT / "manifest.json").read_text()), tasks, docs))
        return
    replacements = read_replacements()
    if args.cmd == "replace":
        replacements.append({"query_id": args.question, "docid": args.doc, "reason": args.reason,
                             "date": time.strftime("%Y-%m-%d")})
    data = json.loads((bm.DATA / "manifest.json").read_text())
    versions = {k: {"repo": data[k]["repo"], "revision": data[k]["revision"]} for k in ("dataset", "corpus")}
    m = write_sample(tasks, load_negatives(), docs, bm.load_config("selection"), replacements, versions=versions)
    if args.cmd == "replace":                       # recorded only after the rebuild succeeded
        _write_csv(OUT / "replacements.csv", replacements, ["query_id", "docid", "reason", "date"])
    print(f"{m['n_eligible']} eligible; sample: {[q['query_id'] for q in m['questions']]}")


if __name__ == "__main__":
    main()
