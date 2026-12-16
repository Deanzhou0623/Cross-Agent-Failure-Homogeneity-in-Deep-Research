# Which document do models open next? A short summary

*Results from 2026-12-16, reviewed by the author.*

## In short

We tested whether AI models pick documents for shallow reasons, such as a familiar website, and whether misleading documents draw them in. **We found no clear sign of either.** The models mostly picked useful documents. The main exception was one question where the same misleading document drew all three models.

This was a small test with 10 questions, so it can suggest what to study next but cannot prove a general pattern.

## Why we did this

A research agent searches, sees a list of results, and has to choose what to open. If models share the same bad habits at that step, they would fail in the same way. This pilot looks at that one step alone.

## What we did

1. Took 10 random questions from BrowseComp-Plus, a benchmark of hard research questions.
2. Gave each question 5 documents: 1 the benchmark marks as evidence ("gold") and 4 others found by searching for the question.
3. Read and labelled all 50 documents by hand before any model ran. 16 were **useful** (the 10 gold documents and 6 others), 15 were **near-misses** that look relevant but do not help, and 19 were **irrelevant**.
4. Showed each model the question with 5 short previews (title, URL, first 150 words) and asked which one it would open next.
5. Repeated each question with the documents in 3 different orders.

Three models took the test: Claude Haiku 5.5, gpt-oss-120b and gpt-6.1-terra. That made 90 calls and cost $0.12.

## What we found

10 of the 90 replies had no choice we could read, which leaves 80.

| The model picked | Times, out of 80 | If it picked at random |
|---|---|---|
| A useful document | 69 | 24 |
| A near-miss | 9 | 24 |
| An irrelevant document | 2 | 32 |

- **No shallow preference showed up.** Well-known sources were picked about as often as random picks would. Title wording and position in the list showed no consistent effect either.
- **One near-miss drew all three models.** It accounts for 7 of the 9 near-miss picks, all on question 529. Its preview fits the first clue in the question. The full text conflicts with a later clue, but the preview does not show that, so opening it was a reasonable choice.
- **One irrelevant document was also picked by more than one model.** On question 804, gpt-oss and Terra each picked it once, in different orders, so it was not a stable choice. Those are the 2 irrelevant picks in the table.
- **Strong gold previews were always picked.** When the gold preview was clearly helpful (5 questions), all 44 readable picks were gold. When it gave only a partial hint (the other 5), 23 of 36 were.

## More detail

- Full design and limits: [specs/05-document-selection.md](../../specs/05-document-selection.md)
- The 50 labels: [labels_a.csv](labels_a.csv)
- What each preview looked like: [preview_features.csv](preview_features.csv)
- What each model picked: [selections.csv](selections.csv)
- Question-by-question analysis: [case_analysis.md](case_analysis.md)
- Proposed next step, not run: [intervention_proposal.md](intervention_proposal.md)

The model logs are in `results/selection_run/`, encrypted. Question and document text is not in this repository, because BrowseComp-Plus asks that it not be published in plain text.
