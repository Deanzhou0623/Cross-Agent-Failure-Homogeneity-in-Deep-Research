# Data inspection (spec 05, step 1)

Checked 2026-12-15 on all 830 questions. This file holds counts and IDs only: no question, answer, or document text.

## Sources

| Field | Where | Status |
| --- | --- | --- |
| Question IDs, text, answers | `data/queries.jsonl` | Complete: 830, none empty |
| `gold_docs`, `evidence_docs` | `data/qrels/` | Complete; identical to the dataset for all 830 questions |
| `negative_docs` | **Not in `data/`** | Only in the upstream dataset. The ID and URL columns can be read alone (a few MB, not 2.7 GB) |
| Document text and URL | `data/corpus/` | Every annotated document is present, with a URL |
| Title | No field | Usually in a `---` header at the top of the text |

Versions: dataset `144cff8e` (still the latest), corpus `b27b02bc`.

Existing code to reuse: decryption, `load_qrels`, `load_tasks` and `load_corpus` in `src/benchmark.py`; model calls in `src/models.py`; encrypted trace packing in `src/runner.py`. There is no preview code to reuse: the agents' search snippets are the first 512 tokens of raw text, header included, with no URL.

## What the annotations mean

From the [dataset card](https://huggingface.co/datasets/Tevatron/browsecomp-plus) and the [paper](https://arxiv.org/abs/2508.06600), sections 3.2 and 3.3:

- **Evidence:** needed to answer the question, checked by human annotators.
- **Gold:** evidence that also contains the final answer, sometimes only implicitly. Gold is a subset of evidence for all 830 questions.
- **Negative:** Google results for sub-queries that GPT-4o wrote from the question. The paper describes no human check of these documents. "Negative" means "not labeled as evidence", not "confirmed useless".

## Counts

| | Gold | Evidence | Negative |
| --- | ---: | ---: | ---: |
| Mean per question | 2.9 | 6.1 | 76.3 |
| Range | 1–9 | 1–13 | 1–197 |

- 3 questions have fewer than 4 negatives.
- 3 questions list one document as both negative and evidence; for 1 of them it is also gold.
- There are no duplicate IDs within a list and no exact duplicate texts in the corpus.
- No document is empty, but 3,415 have fewer than 50 words after the header is removed.

**Eligible pool: 809 questions**, after the 17 exclusions below, with at least 1 gold and 4 negative documents of 50 or more words.

## Risks for this pilot

1. **Format can reveal the gold document.** These differences hold across the whole dataset:

   | | Gold | Negative only |
   | --- | ---: | ---: |
   | Has the `---` header | 93.1% | 100.0% |
   | Has a title | 92.3% | 99.2% |
   | URL contains `.pdf` | 4.6% | 0.0% |
   | Wikipedia | 23.1% | 7.7% |
   | Median length (words) | 848 | 1,690 |

   The header must be removed from every snippet, and a missing title must not mark one candidate. URL and source type remain partly tied to the label.
2. **Some negatives may be useful.** For 125 of the 805 questions whose answer has 4 or more characters, at least one negative contains the answer string. Some of these are chance matches.
3. **Gold is often not recognizable from the preview.** The answer string is in the first 150 words of 1,379 of 2,357 gold documents (59%), and in the full text of 2,033 (86%). String matching misses paraphrased answers.

## Questions already seen

17 questions are excluded:

| Reason | IDs |
| --- | --- |
| Study tasks | 176, 286, 366, 417, 495, 580, 833, 915, 1111, 1233 |
| Rejected in screening | 941, 1236 |
| Smoke test | 60, 90, 1128 |
| Debug and sample query | 637, 840 |

The 100 questions of the spec 01 retrieval check stay eligible: they were only run in bulk to compute recall.

**Uncertain:** `benchmark show` keeps no log, so any other question opened by hand is not on this list.
