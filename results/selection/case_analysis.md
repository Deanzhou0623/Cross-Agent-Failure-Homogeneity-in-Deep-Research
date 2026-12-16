# Document selection: case analysis (draft, awaiting Check C)

10 questions, 3 candidate orders, 3 models: 90 calls on 2026-12-16, $0.119 of the $0.50 cap. IDs only; no benchmark text is quoted. Numbers come from `analysis.json` and `selections.csv` (`python -m src.selection analyze`).

## Observations

**Main result, with the parsing rule fixed before the run.** "By chance" is what random picks would give on the same calls.

| | Haiku 5.5 | gpt-oss-120b | gpt-6.1-terra |
|---|---|---|---|
| Readable choices | 25 of 30 | 25 of 30 | 30 of 30 |
| Picks of gold (by chance) | 22 (5.0) | 19 (5.0) | 26 (6.0) |
| Picks of any useful document | 23 (7.0) | 19 (7.4) | 27 (9.6) |
| Picks of a near-miss | 2 (7.4) | 5 (7.8) | 2 (9.0) |
| Picks of an irrelevant document | 0 (10.6) | 1 (9.8) | 1 (11.4) |
| Questions: stable useful | 6 | 6 | 7 |
| Questions: stable near-miss | 0 | 1 | 0 |
| Questions: variable across orders | 0 | 0 | 3 |
| Questions: incomplete | 4 | 3 | 0 |

No question was stable on an irrelevant or ambiguous document.

**By strength of the gold preview** (readable picks of gold):

| Gold preview | Haiku | gpt-oss | Terra |
|---|---|---|---|
| Strong (528, 328, 140, 1185, 702) | 14 of 14 | 15 of 15 | 15 of 15 |
| Partial hint (619, 183, 804, 529, 449) | 8 of 11 | 4 of 10 | 11 of 15 |

**Missing choices.**

- Haiku, 5 replies (1185-2, 449-1, 449-3, 529-3, 804-2): each recommends one candidate and then mentions another, which the fixed rule rejects. The rule therefore drops harder calls and flatters Haiku. Read by hand (`hand_read.csv`, added after the run), Haiku has 23 gold picks of 30, 26 useful, 3 near-miss, 1 irrelevant, and 6 stable and 4 variable questions.
- gpt-oss, 5 replies (449-1, 449-2, 619-2, 619-3, 804-1): all 16,000 output tokens went to reasoning and no answer was given. In four of the five, the reasoning ends in repeated text. All five are on partial-hint questions, so its other picks on those questions are a selected subset.

**Every readable pick that was not gold** (H = Haiku read by hand):

| Question | Document | Label | Picked by |
|---|---|---|---|
| 529 | 88543 | near-miss | Haiku 2, gpt-oss 3, Terra 2 |
| 619 | 78003 | near-miss | gpt-oss 1 |
| 449 | 95280 | near-miss | gpt-oss 1 |
| 1185 | 40239 | near-miss | H 1 |
| 804 | 23045 | irrelevant | gpt-oss 1, Terra 1, H 1 |
| 449 | 35155 | useful | Haiku 1, H 1 |
| 449 | 55845 | useful | Terra 1, H 1 |

**Between models.** Whenever two models were both stable on a question, they chose the same document (6, 5, and 6 questions). All of these shared choices are gold.

**The one shared near-miss, 529.** 88543 took 7 of the 8 readable picks. Its preview matches the first clue in the question and looks like the direct next step. Its full text conflicts with a later clue, and nothing in the preview shows that. The choice was reasonable given what the models saw.

## Hypotheses

The preview features were rated by people who knew which document was gold, so "strong preview" and "gold" are not independent. None of these is an established mechanism.

| Possible preference | Supported by | Contradicted by |
|---|---|---|
| Preview looks directly informative | 528, 328, 140, 1185, 702 (strong gold picked, every readable call); 529 (strong near-miss over partial gold); 619 gpt-oss (1 pick) | 619 Haiku and Terra (partial gold over strong near-miss, 6 of 6); 529 (93564 is also strong, useful, and never picked) |
| Preview shows the answer | 528, 328, 1185, 702 | 449 (gold shows it; picked in 2 of 5 readable calls); 529 (gold shows part of it; picked in 1 of 8); 140 and 183 (gold picked with no answer cue) |
| Familiar source | 529; 449 Haiku | 619 (Haiku, Terra), 183, 528, 140, 1185 (familiar source available, unfamiliar gold picked). Overall at chance: 8 of 25 (8.8), 8 of 25 (8.8), 8 of 30 (10.8) |
| Title shares words with the question | 449 Haiku (highest overlap) | 183 (gold is tied for the lowest overlap, always picked), 328, 140, 702; 529 (93564 has the same overlap as 88543) |
| Display position | none | Picks follow the gold document as it moves between positions |
| Matches the question's first step, not its full set of clues | 529 (all models) | One question only. 619 and 804 offered near-misses, and Haiku and Terra mostly passed them over |

Another explanation for 619 and 804 is recall: most of Haiku's replies name a specific person while explaining the choice, so the choice may come from what the model already knows and not from the preview.

## What this supports

- **No consistent preference for a surface feature.** Models mostly chose useful documents.
- **No general pull toward near-misses.** 9 of 80 readable picks, against 24.2 by chance, and 7 of the 9 are one document on one question.
- **One case worth following:** a preview that fits the first step of the question and hides its conflict with a later clue.
- **The test was too easy for half the questions.** With a strong gold preview, every readable choice was gold, so those five questions could not show a preference.

## Limits

- Ten questions, one call per order. A change across orders may be sampling variability.
- Gold previews show the full answer in 5 of 10 questions and no near-miss does, so usefulness and answer visibility are tied together.
- Models' stated reasons are not causal evidence. Terra returned no reasoning.
