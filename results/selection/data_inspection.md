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
- No document is empty, but 5,763 have fewer than 100 words after the header is removed.

**Eligible pool: 792 questions so far**, with at least 1 gold and 4 negative documents of 100 or more words. Without exclusions it is 822; the 30 known exclusions below remove 30. The 18 IDs still missing will lower it further.

Length does not prove that a document is usable. A trial of simple content checks (few letters, garbled characters, repeated lines, error or access pages) flagged 58 of 2,320 gold documents and 933 of 58,876 negatives that pass the length rule. These are prompts for review, not confirmed faults.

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

**30 known so far; the list is not complete.** All of them are excluded.

| Source | IDs |
| --- | --- |
| This repo: study tasks | 176, 286, 366, 417, 495, 580, 833, 915, 1111, 1233 |
| This repo: rejected in screening | 941, 1236 |
| This repo: smoke test | 60, 90, 1128 |
| This repo: debug and sample query | 637, 840 |
| Earlier project (Question's Gambit): five-question trace comparison | 244, 770, 781, 788, 792 |
| Earlier project: second five-question batch | 126, 279, 685, 865, 1043 |
| Earlier project: picked with the first batch, then not used | 793 |
| Earlier project: 20-question experiment | 22, 484, **18 more not recovered** |

**The 20-question list is missing.** The earlier repo commits the scripts but not the sampled IDs (`subset.json`, `q20.tsv`), and no local copy was found. ID 484 is named in that project's write-up, and 22 appears in local session history. The draw was deterministic (seed 42 on a subset built from local BM25 results), so it can be rebuilt. **The sample must not be drawn until these 18 IDs are known.**

**Other limits:**

- Questions opened by hand were not always recorded, so some may be missing from this list. The author confirmed this on 2026-12-15.
- The 100 questions of the spec 01 retrieval check stay eligible: they were only run in bulk to compute recall.
