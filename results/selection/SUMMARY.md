# Which document do models open next? A short summary

*Results from 2026-12-16. They are preliminary: the numbers are final for this run, but the author has not finished reviewing the interpretation.*

## In short

We tested whether AI models pick documents for shallow reasons, such as a familiar website, and whether misleading documents draw them in. **We found no clear sign of either.** The models mostly picked useful documents. The exception was one question where the same misleading document drew all three models.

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
- **One near-miss fooled all three models.** It accounts for 7 of the 9 near-miss picks, all on one question (ID 529). Its preview fits the first clue in the question. The full text conflicts with a later clue, but the preview does not show that. Opening it was reasonable, and it leads to a dead end.
- **Half the questions were too easy.** On 5 questions the gold preview was clearly the best, and every readable pick was gold. Those questions could not reveal a bad habit.

## What to be careful about

- **10 questions is very few,** and the main near-miss finding rests on one of them.
- **The 10 unreadable replies were mostly on harder questions.** In 5, Haiku made a clear choice but also mentioned another document, which our fixed reading rule does not accept. In the other 5, gpt-oss used its whole output limit on reasoning and never answered. The table may therefore look slightly better than the models deserve.
- **Changes between orders may be randomness,** because each order was run once.
- **Useful documents often showed the answer in their preview.** We cannot fully separate "picks useful documents" from "picks previews that show the answer".

## What could come next

A broader search for shallow preferences does not look promising. The more interesting case is question 529: a preview that looks right but hides a conflict. A follow-up could use only questions like that, and test whether showing the conflict in the preview changes the choice. This is an idea, not yet a plan, and nothing has been run.

## Where feedback would help

1. Is choosing from 5 previews a fair stand-in for what a research agent does?
2. Is the "tempting preview that hides a conflict" case worth a follow-up?
3. Is there another explanation for these results that we missed?

## More detail

- Full design and limits: [specs/05-document-selection.md](../../specs/05-document-selection.md)
- The 50 labels: [labels_a.csv](labels_a.csv)
- What each preview looked like: [preview_features.csv](preview_features.csv)

The choices and encrypted model logs will follow in the next pull request. Question and document text is not in this repository, because BrowseComp-Plus asks that it not be published in plain text.
