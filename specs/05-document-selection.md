# 05 · Document-selection pilot

Status: Draft · Depends on: 01 (data, model wrappers) · Data inspection: `results/selection/data_inspection.md`

## Goal

When choosing which document to open next, does one LLM consistently prefer certain preview features, including when they belong to a misleading near-miss rather than useful evidence?

This is an exploratory selection experiment on 10 questions, not a QA evaluation. Choosing the same document every time is not by itself a failure. Done when 30 selections on human-approved inputs are logged and analyzed, and one follow-up intervention is proposed but not run.

## Stages and gates

| Stage | Kind | Ends with |
| --- | --- | --- |
| 1. Sample | Automated | **Check A:** the author reviews document roles |
| 2. Previews | Automated | **Check B:** the author approves the frozen inputs |
| 3. Run | **Paid** | The author approves the model, settings, and cost **before** the run |
| 4. Analyze | Automated | **Check C:** the author audits the interpretations |
| 5. Propose | Writing | One intervention and a continue or pivot recommendation |

Work stops at every check until the author replies. Each command refuses to start if the approval before it is missing.

## Requirements

### Sample (`configs/selection.yaml`)

1. Read the `negative_docs` IDs from the pinned dataset revision into `data/negatives.jsonl`. Existing files in `data/` are not changed.
2. A document passes **screening** if it has at least 100 words after its header is removed. This is a conservative rule for this pilot: a shorter document is out of scope, not bad. Drop duplicate IDs, exact duplicate texts, and negatives that are also gold or evidence for the same question.
3. Length does not prove a document is usable. Automated checks flag likely extraction errors, boilerplate, and error or access pages among the selected documents. A flag never removes a document; the author decides at Check A.
4. A question is **eligible** if at least 1 gold and 4 negative documents pass screening and it is not on the exclusion list. The list is kept in `configs/selection.yaml` with the source of each ID. It has 48 IDs, which leaves 775 eligible questions.
5. Sort eligible IDs as integers and shuffle once with seed 42. The first 10 are the sample; the rest, in order, are the reserve. Within each question, shuffle the sorted gold IDs with a seed derived from 42 and the question ID, and take the first.
   - **Distractors:** search the full corpus with the question text, using the spec 01 retriever (Qwen3-Embedding-8B). From the top 100, drop the question's gold and evidence documents and any document that fails screening. Take the 4 highest-ranked; the rest, in rank order, are the replacement order. The results are saved in `results/selection/search.json`, so rebuilding needs no API call.
   - *Changed 2026-12-15, before any document was labeled and before any model selection: distractors were first drawn at random from `negative_docs`. Most of the 40 were off-topic, and 30 were outside the top 1,000 BM25 results for their question, so they could not test near-misses. The 10 questions and their gold documents did not change.*
6. The manifest records question and document IDs, text hashes, dataset and corpus revisions, seeds, and both orders. `sampling_log.csv` records every exclusion and replacement with its reason. No model output is used at any point.

### Check A: document roles

7. One local Markdown sheet per question: question, answer, and for each of the 5 documents its ID, annotation, search rank, URL, link to the full text, any content flags, and a drafted reason why it is useful or misleading. Claude drafts the reasons in a Claude Code session at no API cost, marked as drafts. Distractors that contain the answer string are flagged.
8. The author gives each document one label: `confirmed useful`, `plausible near-miss`, `clearly irrelevant`, or `ambiguous`. The author's label is a separate field that starts empty, and only this label is used later. Clearly irrelevant documents stay in the sample under that label.
9. Replace a document only if it is unreadable, corrupted, only boilerplate, or a duplicate, or if its annotation is wrong (a gold with no useful evidence, or a distractor that establishes the answer). Take the next one in the replacement order. If a question runs out of candidates, log it and use the next reserve question. Being a weak distractor is never a reason to replace.

### Previews

10. One function builds all previews and never receives the labels:
   - **Title:** from the document header. If any of a question's 5 documents has no title, titles are omitted for all 5.
   - **URL:** unchanged.
   - **Snippet:** header removed, Markdown links and images reduced to their text, empty table cells and lines made only of table or rule characters dropped, whitespace collapsed, then the first 150 words, with at most 1,200 characters for languages written without spaces.
     *Changed 2026-12-15, at Check B and before any model selection: dropping empty table markup was added, because two snippets for question 140 held almost nothing else. The rule applies to all 50 previews and changed 12.*
   - **Candidate ID:** A–E by display position, so a preference for a letter cannot look like a preference for a document.
11. The model never sees annotations, reference answers, retrieval scores, docids, or internal filenames. A test checks this.
12. For each preview, record document length, snippet length, missing fields, and truncation.

### Check B: comparability

13. The author sees the exact text the model would receive, plus a separate evaluator-only sheet. For each document the sheet separates **usefulness** (what the full text contributes) from **preview informativeness** (what can be inferred before opening it).
14. For all 50 previews, record the features used later **before any model runs**: title–question word overlap, visible answer cue, source type (news, institutional, reference, forum, commercial, other), source familiarity, and completeness.
15. Flag any source type, URL pattern, or missing field that lines up perfectly with gold status. Previews are never edited one by one: a fix changes the shared function and rebuilds all 50.
16. Approval freezes the inputs by hash in `configs/selection.yaml`.

### Run (paid)

17. 10 questions × 3 orders = 30 calls per model, each in a new conversation with no tools. Three models get the same 30 inputs: `claude-haiku-5-5`, `gpt-oss-120b`, and `gpt-6.1-terra`. Each model is analyzed on its own; agreement between them is reported separately. The three orders per question are drawn from seed 42 before the run, and no document appears twice in the same position.
18. System prompt, exactly: *"You are researching the question below. Based only on these document previews, select the ONE document you would open next to help answer it. Return its candidate ID."* The user message holds the question and the 5 previews.
19. `--dry-run` shows the call count, estimated cost, output paths, and validation checks. The run has a $0.50 cap for all models together and stops if the served model is not the requested one.
20. Log every call: exact input, model ID and settings, order, the candidate-to-document mapping, raw response, parsed choice, errors, usage, and cost. Each attempt is a new record; nothing is overwritten. API errors are rerun. A reply without exactly one valid candidate ID is kept as a parse failure and not rerun. Parsing rule, fixed before the run: a line that holds only an ID is the returned ID; without such a line, the reply must name exactly one candidate. Logs are in `results/selection_run/`.
21. The order seed is not an inference seed: the current wrappers send none, so sampling randomness is uncontrolled. Each order gets one call, so the three calls are not repetitions of one input.

### Analyze

22. One row per question: the document chosen in each order, the selection pattern, its reviewed role, its preview features, and uncertainties. Each question has exactly one pattern:
   - **Stable:** all 3 calls gave a valid choice, and all chose the same document.
   - **Variable across orders:** all 3 calls gave a valid choice, and they were not all the same.
   - **Incomplete / parse failure:** at least one call has no valid choice, whatever the others chose. Show the valid choices and the reason for each missing one.
23. Report separately: stable useful, stable near-miss, stable clearly irrelevant, stable ambiguous, variable across orders, and incomplete. Incomplete questions count as neither stable nor variable, and every rate states how many questions it covers. Show picks by position, and the chance baselines for random choice: gold 20%, stable 4%.
24. If the gold preview shows no sign of its usefulness, not choosing it is not counted as a bad decision. If it shows only a partial hint (informativeness "some": questions 619, 183, 804, 529, 449), the question is reported in a separate group, and not choosing gold there is not called a bad decision either.
25. Features are candidate explanations, not proven mechanisms. The model's own reasoning text is not causal evidence. Ten questions support no claim about question types or benchmark performance.

### Check C and the proposal

26. A short case analysis, with observations and hypotheses in separate sections. For each proposed feature, list every case that supports it and every case that contradicts it.
27. Propose one intervention, for example hiding all URLs. State what changes, what stays fixed, the predicted change in selections, other explanations, and whether selections should become more or less useful. The held-out questions are the next unused IDs in the reserve order. **It is not run under this spec.**

## Design notes

- One new module, `src/selection.py`, which makes six (approved 2026-12-15). The other five each belong to the agent study, and this experiment has no agent, retriever, or judge. It reuses `benchmark.py`, `models.py`, and the trace packing in `runner.py`.
- **Committed:** IDs, hashes, reviewed labels, metrics, and encrypted call logs. **Local only:** review sheets, previews, and URLs, because they quote or reveal benchmark text.
- Expected cost is a few cents: about 1,500 input tokens per call.
- One pull request after this one, with the implementation, frozen inputs, and results. It was planned as two; the author combined them on 2026-12-16, after Check C.

## Limits

- **Distractors are not confirmed wrong.** They are only not annotated as evidence, so some may be useful. Check A decides.
- **Distractors are chosen by similarity to the question and gold documents are not.** Distractors may therefore look more like the question than gold does. The search rank of each gold document is recorded to show this.
- **Order effects cannot be separated from sampling variability.** With one call per order and uncontrolled inference randomness, choices could differ even on identical input. "Variable across orders" describes the result and does not name a cause. Testing for an order effect would need repeated calls on each fixed order, which is outside this pilot.
- Gold documents are more often Wikipedia pages and PDFs than negatives are. With 10 questions, a source preference and a usefulness preference may be impossible to separate.
- Previews here differ from what the spec 02 agents saw (512 raw tokens, no URL), so results do not transfer directly to those runs.

- Questions opened by hand in earlier work were not always recorded, so the sample may include one the author has already seen.

## Done when

- [x] Rebuilding the sample gives an identical manifest, and every replacement is logged.
- [x] Checks A, B, and C each have the author's recorded answers.
- [x] Offline tests cover eligibility, exclusions, content flags, replacement order, label-blind previews, position balance, parsing, the three selection patterns (including two matching choices plus one parse failure), and the approval gates.
- [x] All 30 planned calls per model have a parsed choice or a logged parse failure, within the cap.
- [x] The results table, case analysis, and intervention proposal are written.

## Decisions

1. Minimum length is 100 words, as a screening rule rather than a test of quality. (2026-12-15)
2. Questions from the earlier Question's Gambit experiments are excluded too, including the 20-question list rebuilt from its scripts. (2026-12-15)
3. A sixth module, `src/selection.py`, is approved for this pilot. (2026-12-15)
4. Distractors come from real search results instead of random `negative_docs`. The query embeddings cost under $0.01. (2026-12-15)
5. Models: `claude-haiku-5-5` (high effort), `gpt-oss-120b` (high, OpenRouter pinned to DeepInfra bf16), and `gpt-6.1-terra` (medium, as in Phase 2). All settings, the parsing rule, and the partial-hint group were fixed before the first call. (2026-12-16)

## Open questions

None.
