# Proposed next step: show the most relevant passage instead of the opening

Proposal only. Nothing here has been run, and it needs its own spec and approval.

## Recommendation: pivot

Stop looking for a general preference for surface features. This pilot showed none for source familiarity, title overlap, or position, so hiding URLs is unlikely to teach us much. Study the preview itself: do models pick a weaker document because the opening words do not show what each document contains?

## The change

| | Baseline | Intervention |
|---|---|---|
| Snippet | first 150 words | the 150-word passage that shares the most words with the question |

One function builds every snippet from the question and the document text alone. It never sees labels, answers, or model results, and no snippet is edited by hand.

**What stays fixed:** questions, 5 candidates, titles, URLs, snippet length, candidate orders, prompt, models, and settings. Each question is run in both conditions, so it is compared with itself.

## Prediction

- **Picks should become more useful** where the gold opening gives only a partial hint. In the pilot, gold took 23 of 36 such picks.
- Near-miss picks should fall on those questions.
- If picks do not change, the opening words are probably not what limits the choice.

A free check on the pilot documents, with no model, shows both the promise and a limit. On 529, the new snippet for gold contains a clue the opening missed. The near-miss snippet still does not show its conflict. So the rule may help by making useful documents clearer, not by exposing misleading ones. An exact text match found the answer in the same three gold snippets under both rules (528, 328, 449), so the new rule did not expose more answers there.

## Other explanations to rule out

- **Answer visibility.** The passage may show the answer more often. Record answer cues for both versions before any run and report those questions separately.
- **Word matching.** The passage shares more words with the question by design, for near-misses too. If near-miss picks rise, this is the likely reason.
- **Randomness.** Repeat each order twice, so a change between conditions can be compared with a change between identical calls.
- **Recall.** Models may already know the person or event. The new snippet would not affect that.

## Questions

Use the next unused IDs in the frozen reserve order: 601, 629, 530, 288, 722, and so on. Skip 52, 206, and 1090, whose content was opened while this pilot was built.

Keep the first 10 questions whose gold opening gives only a partial hint. That is judged by the author from the preview, before any model runs and never from model results. Half the pilot questions met this, so about 20 need screening. Judging the gold preview first means only about 20 gold previews and 40 distractors need review, instead of 100 documents.

Selecting this way answers "does a better passage help when the opening is weak?" It does not estimate how often that happens.

## Size and cost

10 questions × 3 orders × 2 conditions × 2 repeats = 120 calls per model, 360 in total. At the pilot's average cost on partial-hint questions, that is about $0.61. Suggested cap: $1.00.

Two decisions for the new spec:

- **gpt-oss-120b** gave no answer in 5 of 15 partial-hint calls. Lower its effort in both conditions, or leave it out.
- **The reading rule** should accept a reply that recommends one candidate first and then mentions another. Fix it before the run.

## Continue or stop

- **Continue** if, in at least two models, more questions gain useful picks than lose them, by more than identical repeats differ.
- **Stop** if the two conditions differ no more than the repeats do.

With 10 questions, either result is a reason to run a larger test or not. It is not proof.
