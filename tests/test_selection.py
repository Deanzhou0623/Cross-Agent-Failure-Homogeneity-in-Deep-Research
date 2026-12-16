"""Offline tests for spec 05, stages 1 to 3: sampling, Check A, previews, Check B, and the run with the mock model."""

import inspect
import json
import random

import pytest
import yaml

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


def test_snippet_is_the_first_words_of_the_body():
    text = "---\ntitle: T\n---\n[![logo](https://x/a_(1).png)](https://x) See [the  site](https://y.org/b \"tip\").\n\n[1] " + LONG * 3
    out = sel.snippet(text)
    assert out.startswith("logo See the site. [1] word0 word1") and "http" not in out and "title" not in out
    assert len(out.split()) == sel.SNIPPET_WORDS
    assert len(sel.snippet("\u5b57" * 5000)) == sel.SNIPPET_CHARS        # text without spaces
    assert sel.title_of(text) == "T" and sel.title_of("title: not a header\n" + LONG) is None


def test_snippet_drops_empty_table_markup_but_keeps_cells():
    table = "| Date | Player ||||||||\n|---|:---:|---|\n| 2025 | | x-y |\n=====\n- item"
    assert sel.snippet(table) == "| Date | Player | 2025 | x-y | - item"


def test_titles_are_omitted_for_all_if_one_is_missing():
    docs = {"1": sel.Doc(f"---\ntitle: One\n---\n{LONG}", "https://a"), "2": sel.Doc(LONG, "https://b")}
    assert {p["title"] for p in sel.build_previews(docs).values()} == {None}
    assert "Title:" not in sel.user_message("q?", list(sel.build_previews(docs).values()))
    docs["2"].text = f"---\ntitle: Two\n---\n{LONG}"
    assert [p["title"] for p in sel.build_previews(docs).values()] == ["One", "Two"]


def test_model_inputs_hold_only_the_question_and_previews():
    tasks, negatives, docs = world()
    for d in docs:                                        # IDs and labels must not arrive through our own code
        docs[d] = sel.Doc(f"---\ntitle: a title\n---\n{LONG} {LONG} unique{d}", "https://x.org/page")
    m, _ = sel.build_sample(tasks, negatives, docs, CFG, ranked())
    rows = sel.build_inputs(m, {q: t.question for q, t in tasks.items()}, docs)
    assert len(rows) == 2 * sel.N_ORDERS
    for r in rows:
        preview = {"title": "a title", "url": "https://x.org/page", "snippet": sel.snippet(docs[r["docids"][0]].text)}
        assert r["user"] == sel.user_message(tasks[r["query_id"]].question, [preview] * 5)
        shown = (r["system"] + r["user"]).lower()
        assert not any(w in shown for w in ("the answer", "gold", "distractor", "negative", "score", "rank", *r["docids"]))
    assert list(inspect.signature(sel.build_previews).parameters) == ["docs"]        # it cannot receive a label


def test_display_orders_are_seeded_and_never_repeat_a_position():
    ids = ["10", "9", "30", "4", "5"]
    orders = sel.display_orders(ids, 42, "7")
    assert orders == sel.display_orders(sorted(ids), 42, "7")             # the given order, gold first, has no effect
    assert len(orders) == sel.N_ORDERS and all(sorted(o) == sorted(ids) for o in orders)
    assert all(len({o[i] for o in orders}) == sel.N_ORDERS for i in range(5))


def test_gold_alignment_flags_a_perfect_confound():
    base = {"familiarity": "low", "opening": "content", "answer_cue": "none", "informativeness": "some", "title_in_header": True}
    rows = [{**base, "role": "gold", "source_type": "forum", "url": "http://a"}] * 2 + \
           [{**base, "role": "distractor", "source_type": "news", "url": "https://b?x"}] * 8
    perfect = {(a["feature"], a["value"]) for a in sel.gold_alignment(rows) if a["perfect"]}
    assert perfect == {("source type", "forum"), ("URL pattern", "http only")}


def test_previews_need_check_a_and_freezing_needs_check_b(tmp_path):
    tasks, negatives, docs = world()
    m = sel.write_sample(tasks, negatives, docs, CFG, ranked(), [], tmp_path)
    with pytest.raises(SystemExit, match="Check A"):
        sel.write_previews(m, tasks, docs, tmp_path)
    pairs = [(q["query_id"], d) for q in m["questions"] for d in (q["gold"], *q["distractors"])]
    sel._write_csv(tmp_path / "labels_a.csv", [{"query_id": q, "docid": d, "role": "", "label": "ambiguous"} for q, d in pairs],
                   ["query_id", "docid", "role", "label"])
    inputs, rows = sel.write_previews(m, tasks, docs, tmp_path)
    assert any("not filled in" in p for p in sel.check_b_problems(m, inputs, rows, tmp_path))

    judged = {"source_type": "news", "familiarity": "low", "answer_cue": "none", "informativeness": "some", "opening": "content",
              "why": "w"}
    drafts = {}
    for q, d in pairs:
        drafts.setdefault(q, {})[d] = dict(judged)
    (tmp_path / "review" / "drafts_b.yaml").write_text(yaml.safe_dump(drafts))
    inputs, rows = sel.write_previews(m, tasks, docs, tmp_path)
    assert len(sel.check_b_problems(m, inputs, rows, tmp_path)) == 2       # nothing is approved yet
    sheets = sorted((tmp_path / "review").glob("check_b_*.md"))
    for p in sheets:
        p.write_text(p.read_text().replace("- [ ] approved", "- [x] approved"))
    sel.write_previews(m, tasks, docs, tmp_path)                           # unchanged, so the approval stays
    assert sel.check_b_problems(m, inputs, rows, tmp_path) == []

    docs[pairs[0][1]].text = docs[pairs[0][1]].text.replace("word1 ", "changed ")
    inputs, rows = sel.write_previews(m, tasks, docs, tmp_path)            # a changed preview needs a new approval
    assert len(sel.check_b_problems(m, inputs, rows, tmp_path)) == 1
    assert list((tmp_path / "review").glob("check_b_*.old"))


def test_committed_input_hashes_match_a_rebuild():
    path = sel.OUT / "inputs_manifest.json"
    if not (path.exists() and (bm.DATA / "corpus").exists()):
        pytest.skip("benchmark data not downloaded")
    m = json.loads((sel.OUT / "manifest.json").read_text())
    rows = sel.build_inputs(m, {q: t.question for q, t in bm.load_tasks().items()}, sel.load_docs())
    assert len(rows) == 30 and sel.inputs_sha(rows) == json.loads(path.read_text())["inputs_sha256"]


@pytest.mark.parametrize("reply, choice", [
    ("B", "B"), ("**C**", "C"), ("Candidate D", "D"), ("candidate ID: E", "E"), ("**Candidate A**", "A"), ("Candidate ID: **B**", "B"),
    ("I would open Candidate B because it lists the match.", "B"), ("**D** - it names the song.", "D"),
    ("C\n\nUnlike Candidate A, it shows the year.", "C"),             # the line with only an ID is the answer
    ("Candidate A is a list. Candidate B is better.", None), ("B\nD", None), ("", None), ("A good choice is hard.", None),
    ("F", None), ("Candidates look weak.", None),
])
def test_parse_choice(reply, choice):
    letter, problem = sel.parse_choice(reply)
    assert letter == choice and (problem is None) == (choice is not None)


MOCK = {"provider": "mock", "model_id": "mock-1", "reasoning": {"effort": "high"}, "max_output_tokens": 1000,
        "price": {"input": 0.1, "output": 0.5}}
RCFG = {"cost_cap_usd": 0.5, "expected_output_tokens": 100}


def mock_rows(n=3):
    return [{"call_id": f"7-{k}", "query_id": "7", "order": k, "docids": ["11", "12", "13", "14", "15"], "system": sel.SYSTEM,
             "user": f"input {k}"} for k in range(1, n + 1)]


def test_run_logs_every_call_and_never_repeats_one(tmp_path):
    rows = mock_rows()
    mock = {**MOCK, "script": [{"text": "Candidate B", "reasoning_summary": "short"}]}
    assert sel.run_calls(rows, mock, RCFG, tmp_path)["done"] == 3
    a = sel.read_attempts("7-1", tmp_path)[0]
    assert (a["choice"], a["chosen_docid"], a["response"], a["user"], a["tools"]) == ("B", "12", "Candidate B", "input 1", [])
    assert a["cost_usd"] > 0 and a["usage"]["output"] == 20 and a["reasoning_summary"] == "short"
    before = {p: p.read_bytes() for p in tmp_path.rglob("*.jsonl")}
    sel.run_calls(rows, mock, RCFG, tmp_path)
    assert before == {p: p.read_bytes() for p in tmp_path.rglob("*.jsonl")}
    assert sel.verify_run(rows, mock, RCFG, tmp_path)[1] == []
    changed = [{**rows[0], "user": "something else"}, *rows[1:]]
    assert any("not the approved one" in p for p in sel.verify_run(changed, mock, RCFG, tmp_path)[1])


def test_parse_failure_is_kept_and_not_rerun(tmp_path):
    rows, bad = mock_rows(1), {**MOCK, "script": [{"text": "Candidate A or Candidate B"}]}
    sel.run_calls(rows, bad, RCFG, tmp_path)
    assert sel.run_plan(rows, bad, RCFG, tmp_path)["todo"] == []
    summary, problems = sel.verify_run(rows, bad, RCFG, tmp_path)
    assert summary["parse_failures"] == 1 and problems == []


def test_api_errors_are_logged_and_rerun_as_a_new_attempt(tmp_path, monkeypatch):
    from src import models
    rows, mock = mock_rows(2), {**MOCK, "script": [{"text": "A"}]}
    real, fail = models.open_conversation, {"on": True}

    def flaky(mcfg, system):
        if fail["on"]:
            raise RuntimeError("overloaded")
        return real(mcfg, system)

    monkeypatch.setattr(models, "open_conversation", flaky)
    assert sel.run_calls(rows, mock, RCFG, tmp_path)["done"] == 0
    with pytest.raises(SystemExit, match="3 API errors"):
        sel.run_calls(mock_rows(3), mock, RCFG, tmp_path)
    fail["on"] = False
    sel.run_calls(rows, mock, RCFG, tmp_path)
    assert [a["status"] for a in sel.read_attempts("7-1", tmp_path)] == ["api_error", "api_error", "ok"]


def test_run_stops_at_the_cap_and_on_a_wrong_model(tmp_path):
    rows = mock_rows()
    bound = sel.call_bound(rows[0], MOCK)
    with pytest.raises(SystemExit, match="cross the cap"):
        sel.run_calls(rows, MOCK, {**RCFG, "cost_cap_usd": bound * 0.9}, tmp_path / "a")
    with pytest.raises(SystemExit, match="cross the cap"):       # the other models' spending counts too
        sel.run_calls(rows, MOCK, {**RCFG, "cost_cap_usd": bound * 1.5}, tmp_path / "a", already=bound)
    assert not (tmp_path / "a").exists()
    other = {**MOCK, "script": [{"text": "A", "served_model": "other-2"}]}
    with pytest.raises(SystemExit, match="got other-2"):
        sel.run_calls(rows, other, RCFG, tmp_path / "b")
    assert len(list((tmp_path / "b").rglob("*.jsonl"))) == 1
    folder = tmp_path / "c" / "7-1"                         # a crash mid-call leaves a start without an end
    folder.mkdir(parents=True)
    (folder / "attempt-1.jsonl").write_text(json.dumps(rows[0]) + "\n")
    plan = sel.run_plan(rows, MOCK, RCFG, tmp_path / "c")
    assert len(plan["todo"]) == 3 and plan["spent_usd"] == pytest.approx(bound, abs=1e-6)


def test_run_needs_the_approved_inputs(tmp_path):
    tasks, negatives, docs = world()
    m = sel.write_sample(tasks, negatives, docs, CFG, ranked(), [], tmp_path)
    with pytest.raises(SystemExit, match="Check A"):
        sel.approved_inputs(m, tasks, docs, {}, tmp_path)
    sel._write_csv(tmp_path / "labels_a.csv", [{"query_id": q["query_id"], "docid": d, "role": "", "label": "ambiguous"}
                                               for q in m["questions"] for d in (q["gold"], *q["distractors"])],
                   ["query_id", "docid", "role", "label"])
    with pytest.raises(SystemExit, match="Check B is not approved"):
        sel.approved_inputs(m, tasks, docs, {"inputs_sha256": None}, tmp_path)
    digest = sel.inputs_sha(sel.build_inputs(m, {q: t.question for q, t in tasks.items()}, docs))
    (tmp_path / "preview_features.csv").write_text("x")
    assert len(sel.approved_inputs(m, tasks, docs, {"inputs_sha256": digest}, tmp_path)) == 6
    docs[m["questions"][0]["gold"]].url += "?changed"
    with pytest.raises(SystemExit, match="not the ones approved"):
        sel.approved_inputs(m, tasks, docs, {"inputs_sha256": digest}, tmp_path)


def test_paid_command_refuses_without_the_confirmed_cost(monkeypatch):
    if not (sel.OUT / "manifest.json").exists() or not (bm.DATA / "corpus").exists():
        pytest.skip("benchmark data not downloaded")
    called = []
    monkeypatch.setattr(sel, "run_calls", lambda *a, **k: called.append(a))
    monkeypatch.setattr(sel, "RUN", bm.ROOT / "results" / "no_such_run")
    monkeypatch.setattr("src.runner.git_dirty", lambda: False)
    sel.main(["run", "--dry-run"])
    for args in (["run"], ["run", "--confirm-cost", "9.99"]):
        with pytest.raises(SystemExit, match="nothing was run"):
            sel.main(args)
    monkeypatch.setattr("src.runner.git_dirty", lambda: True)
    with pytest.raises(SystemExit, match="uncommitted"):
        sel.main(["run", "--confirm-cost", "0.03"])
    assert called == []


def test_selection_patterns():
    assert sel.selection_pattern(["1", "1", "1"]) == "stable"
    assert sel.selection_pattern(["1", "2", "1"]) == "variable across orders"
    assert sel.selection_pattern(["1", "1", None]) == "incomplete"         # two matching choices and one parse failure
    assert sel.selection_pattern(["1", "1"]) == "incomplete"


def test_analysis_counts_patterns_labels_and_chance():
    def feature(q, d, role, label, info):
        return {"query_id": q, "docid": d, "role": role, "label": label, "informativeness": info, "source_type": "news",
                "familiarity": "low", "answer_cue": "none", "opening": "content", "title_overlap": "1"}
    features = [feature(q, f"{q}{i}", "gold" if i == 0 else "distractor", sel.LABELS[min(i, 2)], "strong" if q == "1" else "some")
                for q in ("1", "2", "3") for i in range(5)]
    picks = {"1": ["10", "10", "10"], "2": ["21", "21", "21"], "3": ["30", None, "30"]}
    calls = {"m": [{"query_id": q, "order": k, "chosen_docid": d, "choice": "A" if d else None}
                   for q, ds in picks.items() for k, d in enumerate(ds, 1)]}
    calls["n"] = calls["m"]
    table, out = sel.analyze(calls, features)
    m = out["models"]["m"]
    assert [r["pattern"] for r in table[:3]] == ["stable", "stable", "incomplete"]
    assert m["patterns"] == {"stable": 2, "variable across orders": 0, "incomplete": 1}
    assert m["stable_by_label"]["plausible near-miss"] == 1 and m["stable_gold"] == 1
    assert m["picks_gold"] == {"picks": 5, "of": 8, "by_chance": 1.6}       # 8 valid picks at 1 in 5
    assert m["by_group"]["gold preview partial hint"]["stable plausible near-miss"] == 1
    assert out["agreement"] == {"m and n": {"both stable": 2, "same document": 2}}


def test_hand_reading_only_fills_replies_the_rule_could_not_read():
    def call(cid, choice, response):
        return {"call_id": cid, "choice": choice, "chosen_docid": "9" if choice else None, "response": response, "candidates": {"A": "7", "B": "8"}}
    calls = {"m": [call("1-1", None, "I'd open Candidate A, not Candidate B."), call("1-2", "B", "B"), call("1-3", None, "")]}
    out = sel.with_hand_read(calls, [{"model": "m", "call_id": "1-1", "choice": "A"}])
    assert out["m"][0]["chosen_docid"] == "7" and calls["m"][0]["choice"] is None      # the main result is untouched
    for bad in ("1-2", "1-3", "9-9"):                                                   # already read, empty reply, no such call
        with pytest.raises(SystemExit):
            sel.with_hand_read(calls, [{"model": "m", "call_id": bad, "choice": "A"}])
