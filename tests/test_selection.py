"""Offline tests for spec 05, stage 1: sampling and Check A."""

import json
import random

import pytest

from src import benchmark as bm
from src import selection as sel

LONG = " ".join(f"word{i}" for i in range(120))
CFG = {"seed": 42, "n_questions": 2, "n_distractors": 4, "min_words": 100, "exclude": {"seen before": [3]},
       "search": {"depth": 100, "cost_cap_usd": 0.01}}


def world(n=6, negs=7):
    tasks, negatives, docs = {}, {}, {}
    for q in range(1, n + 1):
        gold, neg = [str(q * 100), str(q * 100 + 1)], [str(q * 100 + 10 + i) for i in range(negs)]
        tasks[str(q)] = bm.TaskRecord(str(q), f"question {q}?", "The Answer", gold + [str(q * 100 + 2)], gold)
        negatives[str(q)] = neg
        for d in gold + neg + [str(q * 100 + 2)]:
            docs[d] = sel.Doc(f"---\ntitle: t{d}\n---\n{d} {LONG}", f"https://x.org/{d}")
    return tasks, negatives, docs


def ranked(n=6, negs=7):
    """Search results: the evidence document first, then the negatives in reverse, then one gold."""
    return {str(q): [str(q * 100 + 2), *[str(q * 100 + 10 + i) for i in reversed(range(negs))], str(q * 100)]
            for q in range(1, n + 1)}


def rep(q, d, reason="corrupted"):
    return {"query_id": q, "docid": d, "reason": reason}


def test_header_is_not_counted():
    assert sel.body("---\ntitle: a\ndate: b\n---\nreal text") == "real text"
    assert sel.body("no header\n---\nmore") == "no header\n---\nmore"
    assert sel.words("---\n" + LONG + "\n---\none two") == 2


def test_screening_drops_short_duplicate_and_evidence_documents():
    docs = {"9": sel.Doc("a " + LONG), "10": sel.Doc("a " + LONG), "11": sel.Doc("short"), "12": sel.Doc("b " + LONG)}
    kept, dropped = sel.screen(["12", "9", "10", "9", "11"], docs, 100, {"12"})
    assert kept == ["9"]                                  # the given order decides which duplicate stays
    assert dict(dropped) == {"10": "exact duplicate text", "11": "under 100 words",
                             "12": "also gold or evidence for this question"}


def test_sample_is_reproducible_and_respects_exclusions():
    tasks, negatives, docs = world()
    negatives["4"] = negatives["4"][:3] + ["400", "402"]   # 3 usable negatives; gold and evidence do not count
    m, log = sel.build_sample(tasks, negatives, docs, CFG, ranked())
    flipped = {k: list(reversed(v)) for k, v in reversed(negatives.items())}
    assert (m, log) == sel.build_sample(dict(reversed(tasks.items())), flipped, docs, CFG, ranked())
    order = ["1", "2", "5", "6"]
    random.Random(42).shuffle(order)
    assert [q["query_id"] for q in m["questions"]] + m["reserve_questions"] == order
    reasons = {r["query_id"]: r["reason"] for r in log if r["action"] == "excluded" and r["level"] == "question"}
    assert reasons == {"3": "already seen: seen before",
                       "4": "only 2 gold and 3 negative documents pass screening"}
    for q in m["questions"]:
        t = tasks[q["query_id"]]
        base = int(q["query_id"]) * 100
        assert q["gold"] in t.gold_docids
        assert q["distractors"] == [str(base + i) for i in (16, 15, 14, 13)]   # rank order, evidence skipped
        assert q["documents"][q["distractors"][0]]["search_rank"] == 2
        assert not set(q["distractor_order"]) & (set(t.gold_docids) | set(t.evidence_docids))


def test_unknown_excluded_id_is_an_error():
    with pytest.raises(ValueError, match="not in the dataset"):
        sel.build_sample(*world(), {**CFG, "exclude": {"x": [999]}}, ranked())


def test_replacement_follows_the_frozen_order():
    data = world()
    q = sel.build_sample(*data, CFG, ranked())[0]["questions"][0]
    qid, old = q["query_id"], q["distractors"][1]
    m, log = sel.build_sample(*data, CFG, ranked(), [rep(qid, old)])
    assert m["questions"][0]["distractors"] == [q["distractors"][0], q["distractor_order"][4], *q["distractors"][2:]]
    assert log[-1] == {"level": "document", "query_id": qid, "docid": old,
                       "action": f"replaced by {q['distractor_order'][4]}", "reason": "corrupted"}
    with pytest.raises(ValueError, match="not in the current sample"):
        sel.build_sample(*data, CFG, ranked(), [rep(qid, old), rep(qid, old)])
    with pytest.raises(ValueError, match="reason"):
        sel.build_sample(*data, CFG, ranked(), [rep(qid, old, "weak distractor")])


def test_exhausted_question_is_replaced_by_the_next_reserve():
    data = world()
    m0 = sel.build_sample(*data, CFG, ranked())[0]
    q = m0["questions"][0]
    m, log = sel.build_sample(*data, CFG, ranked(), [rep(q["query_id"], g) for g in q["gold_order"]])
    assert [x["query_id"] for x in m["questions"]] == [m0["questions"][1]["query_id"], m0["reserve_questions"][0]]
    assert any(r["action"] == "dropped" and r["query_id"] == q["query_id"] for r in log)


def test_content_flags_and_near_duplicates():
    assert sel.content_flags(LONG) == []
    assert "few letters" in sel.content_flags("1 2 3 4 5 | " * 50)
    assert "garbled characters" in sel.content_flags("text (cid:12) " + LONG)
    assert "repeated lines" in sel.content_flags("the same long menu line again\n" * 20)
    assert "error or access page" in sel.content_flags("Please enable JavaScript " + LONG)
    other = " ".join(f"term{i}" for i in range(120))
    assert sel.near_duplicates({"1": LONG, "2": "intro " + LONG, "3": other}) == [("1", "2")]
    assert sel.contains_answer("it was  The\nAnswer.", "the answer") and not sel.contains_answer("in 7 days", "7")


def test_sheets_start_unlabeled_and_never_lose_labels(tmp_path):
    tasks, negatives, docs = world()
    m = sel.write_sample(tasks, negatives, docs, CFG, ranked(), [], tmp_path)
    assert sel.write_sheets(m, tasks, docs, tmp_path) == (2, 0)
    rows, problems = sel.collect_labels(m, tmp_path)
    assert len(rows) == len(problems) == 10                # every label starts empty and blocks the check

    q = m["questions"][0]
    p = tmp_path / "review" / f"check_a_{q['query_id']}.md"
    p.write_text(p.read_text().replace("- [ ] ambiguous", "- [x] ambiguous"))
    assert sel.write_sheets(m, tasks, docs, tmp_path) == (1, 1)
    rows, problems = sel.collect_labels(m, tmp_path)
    assert [r["label"] for r in rows[:5]] == ["ambiguous"] * 5 and len(problems) == 5

    m2 = sel.write_sample(tasks, negatives, docs, CFG, ranked(), [rep(q["query_id"], q["gold"])], tmp_path)
    assert any("does not match" in x for x in sel.collect_labels(m2, tmp_path)[1])
    sel.write_sheets(m2, tasks, docs, tmp_path)
    assert list((tmp_path / "review").glob("*.old"))       # the labeled sheet is kept aside


def test_search_is_capped_saved_and_never_repeated():
    tasks, _, _ = world()
    cfg = {"retrieval": {"query_embedding": {"price_per_m_tokens": 0.01, "task_prefix": "Query:"}}}
    calls = []

    class Backend:
        index_version, last_usage = "v1", {"embedding_tokens": 5, "embedding_cost_usd": 5e-8}

        def search(self, query, k):
            calls.append((query, k))
            return [{"docid": "7", "score": 0.5, "text": "t"}]

    saved = {"1": {"hits": []}}
    assert sel.search_questions(["1", "2"], tasks, saved, Backend, cfg, CFG, dry_run=True)["calls"] == 1
    assert calls == [] and set(saved) == {"1"}
    assert sel.search_questions(["1", "2"], tasks, saved, Backend, cfg, CFG)["cost_usd"] == 5e-8
    assert calls == [("question 2?", 100)] and sel.ranked_ids(saved) == {"1": [], "2": ["7"]}
    with pytest.raises(SystemExit, match="over the cap"):
        sel.search_questions(["3"], tasks, saved, Backend, cfg, {**CFG, "search": {"depth": 1, "cost_cap_usd": 0}})
    assert len(calls) == 1


def test_question_without_search_results_is_an_error():
    with pytest.raises(ValueError, match="no search results"):
        sel.build_sample(*world(), CFG, {})


def test_two_marks_on_one_document_is_an_error():
    text = "## Document 5 · annotated gold\n- [x] ambiguous\n- [X] clearly irrelevant\n"
    with pytest.raises(ValueError, match="more than one"):
        sel.parse_sheet(text)


def test_committed_manifest_matches_a_rebuild():
    path = sel.OUT / "manifest.json"
    if not (path.exists() and sel.NEGATIVES.exists() and (bm.DATA / "corpus").exists()):
        pytest.skip("benchmark data not downloaded")
    saved = json.loads(path.read_text())
    m, _ = sel.build_sample(bm.load_tasks(), sel.load_negatives(), sel.load_docs(), bm.load_config("selection"),
                            sel.ranked_ids(sel.read_search()), sel.read_replacements())
    saved.pop("versions")
    assert m == saved
