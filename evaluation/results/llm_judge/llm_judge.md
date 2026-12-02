# LLM-as-judge evaluation

This study uses an LLM to score each allo variant for semantic equivalence and naturalness on a 1 to 5 scale, using an anchored rubric checked against a calibration set.

There are two parts. This document covers the rubric, calibration, and scoring of 16,962 variants across the four generation strategies. The second part, revising four constrained-rewriting transforms based on what the judge found, is in [`prompt_revisions.md`](./prompt_revisions.md).

**Main findings**

1. **The judge and the surface metrics mostly measure different things.** Spearman correlation is +0.188 between similarity and judge equivalence, and −0.120 between log perplexity and judge naturalness. Similarity measures vector closeness and perplexity measures how unsurprising GPT-2 finds a string; the judge measures whether the intent is the same and whether the utterance sounds natural. These only partly overlap.

2. **MLM substitution has a large equivalence problem that the surface metrics miss.** MLM variants have a median similarity of 0.87 but a median judge equivalence of 2. 1,840 MLM variants have similarity above 0.85 and equivalence of 2 or below.

3. **Each strategy fails differently.** `llm_paraphrase` is best (88.8% score 4 or higher on both dimensions). `constrained` is solid but varies by transform. MLM sounds natural but changes meaning. Expansion changes meaning by design and has the highest naturalness of any strategy (99.5% rated 4 or higher).

## Why add a judge

allo scores variants on cosine similarity (`all-MiniLM-L6-v2`) and GPT-2 perplexity. The scoring ranges study (`scoring_ranges.md`) found three blind spots in those metrics:

1. **Named entities and numbers.** Similarity handles these inconsistently. "Set a timer for 8am" and "Set a timer for 9am" score about 0.93 despite meaning different things, while "what's the capital of australia" and "what's the capital of babylon" score 0.059, as if they were unrelated.
2. **Synonymy.** "kill the lights" and "turn off the lights" score about 0.62 despite meaning the same thing.
3. **Perplexity on short disfluent utterances.** GPT-2 gives "um can you remind me to" very high perplexity even though it is normal speech.

An LLM judge can read seed and variant together and assess intent directly. The judge has its own biases, which is what the calibration step checks.

## Method

### Model and prompt

The judge is `claude-haiku-4-5`, run through the Anthropic batch API at temperature 0 with prompt caching. Batch mode halves the cost, and caching spreads the cost of the rubric and examples across all 16,962 calls.

The prompt is locked as `PROMPT_VERSION="v1.0-locked"` in `evaluation/studies/judge_prompt.py`. Every scored row records the prompt version, and any prompt change bumps the version and invalidates earlier aggregates.

### Dimensions

- **Semantic equivalence:** does the variant express the same intent as the seed?
- **Naturalness:** would a native English speaker say this?

I also considered a third dimension, intent preservation, and dropped it. On the calibration set it tracked equivalence almost exactly, and inspection showed it was the same construct under another name.

Naturalness is judged on the variant alone, without the seed. Read next to the seed, natural variants can sound stilted (the reader expects a paraphrase), and odd ones can seem fine. Judging the variant alone removes that effect.

### Rubric

Each dimension has a 1 to 5 anchored rubric with worked examples. Full version in [`rubric.md`](./rubric.md).

- **Equivalence 5, equivalent:** same proposition, request, or question; includes paraphrases with little shared vocabulary
- **Equivalence 4, closely related:** same core meaning with a minor shift in scope, specificity, emphasis, or politeness
- **Equivalence 3, adjacent:** related but meaningfully different action, scope, or referent in the same domain
- **Equivalence 2, loosely related:** shares structure or topic but says something substantially different; includes changed named entities
- **Equivalence 1, unrelated**

- **Naturalness 5, fluent:** natural English; short or casual utterances are fine
- **Naturalness 4, slightly marked:** fluent but mildly unidiomatic
- **Naturalness 3, awkward:** grammatical but stilted
- **Naturalness 2, strained:** grammatical problems or odd collocations, meaning still recoverable
- **Naturalness 1, broken:** ungrammatical or incoherent

The prompt has three worked examples: a clean paraphrase (5/5), a named-entity swap (equivalence 2, naturalness 5), and a paraphrase with almost no shared vocabulary (5/5). They ground the anchors, but they can also pull scores on nearby variants toward the example's verdict (see Limitations).

### Cost

The full run cost $14, about $0.0008 per call. Without batching and caching it would have been about $56.

## Calibration

Before the full run, I scored 50 variants myself and compared my scores with the judge's, then looked at every disagreement before locking the prompt.

### Calibration set

50 variants from a pilot run, stratified across:

- all four strategies (about 12 each)
- the three blind spots above (16 variants)
- a range of quality: clear successes, clear failures, and ambiguous cases

The 16 blind-spot cases matter most, since they test whether the judge gets right what the surface metrics get wrong.

### Results

| Dimension | Exact match | Within ±1 | Within ±2 |
|:---|---:|---:|---:|
| Equivalence | 42% | 88% | 98% |
| Naturalness | 62% | 92% | 98% |

The judge was stricter than me on equivalence (mean difference −0.56) and slightly more lenient on naturalness (+0.20). Figures are from `llm_judge_calibration_v1.csv`.

The judge got all 16 blind-spot cases right. It caught changed times, dates, and names despite high similarity; rated "kill the lights" equivalent to "turn off the lights" despite low similarity; and rated short disfluent utterances natural despite high perplexity.

I took the within-±1 rates and the 16/16 blind-spot result as enough to proceed.

### What calibration does and doesn't show

**One annotator.** I produced all 50 reference scores. Calibration shows the judge agrees with me, not that either of us is right. The blind-spot cases have unambiguous answers and give some protection, but most of the set does not. Inter-annotator agreement on a 50 to 100 variant subset (Cohen's κ or Krippendorff's α) is the obvious next step.

**Anchor leakage.** Row 1 of the calibration set was the named-entity worked example verbatim, and the judge gave it a word-for-word identical rationale. Few aggregate variants will be that close to an example, but ones in the general neighborhood may be pulled toward it. Replacing the examples with synthetic seeds outside the test distribution would remove this.

## Full scoring run

The judge scored 16,959 of 16,962 variants (99.98%) from the scoring ranges aggregate at `--n=50`. The three failures were one API error, one malformed JSON response, and one batch timeout. Cost $14; about 4 hours including batch wait.

### Results by strategy

| Strategy | n | Mean eq | %eq≤2 | %eq≥4 | Mean nat | %nat≤2 | %nat≥4 | Clean rate |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| llm_paraphrase | 5,154 | 4.38 | 1.5% | 90.8% | 4.67 | 0.3% | 97.1% | **88.8%** |
| constrained | 5,143 | 3.81 | 12.3% | 69.1% | 3.96 | 9.4% | 71.5% | 54.9% |
| mlm_substitution | 5,274 | 2.29 | **75.0%** | 14.9% | 3.34 | 35.9% | 51.7% | 8.8% |
| expansion | 1,388 | 2.70 | 43.5% | 14.4% | **4.83** | 0.1% | **99.5%** | 14.4% |

Clean rate = share of variants rated 4 or higher on both dimensions.

**`llm_paraphrase`** works: 88.8% clean, 1.5% equivalence failures. This is the strategy closest to what the judge is measuring.

**`constrained`** has a mean equivalence of 3.81 and a 54.9% clean rate, with wide variation by transform. Four transforms (`negative_framing`, `modal_should`, `passive_voice`, `time_framed`) account for a disproportionate share of failures; v1.1 revised them (see `prompt_revisions.md`). The other eleven range from `indirect_need` (mean equivalence 4.46) to `progressive_desire` (3.50).

**`mlm_substitution`** has a structural problem: 75% of variants score 2 or below on equivalence. DistilBERT's single-word substitutions are grammatical (naturalness mean 3.34; 51.7% rated 4 or higher) but often change the action or the referent. The judge sees this; similarity doesn't (median 0.87). This is the clearest case of the two kinds of metric diverging, and the most important finding for allo's design.

**`expansion`** scores low on equivalence by design (43.5% at 2 or below), since it generates adjacent intents. It has the highest naturalness (99.5% at 4 or higher) because the LLM writes fresh utterances instead of transforming the seed. Filter expansion output on equivalence, or treat it as non-paraphrase data, before using it for training.

## Correlation with surface metrics

### Overall Spearman (n=16,959)

- Similarity vs judge equivalence: +0.188
- Log perplexity vs judge naturalness: −0.120

Both go in the expected direction, but they are weak.

### By strategy

| Strategy | sim ↔ judge_equiv | log(ppl) ↔ judge_natural |
|:---|---:|---:|
| llm_paraphrase | +0.212 | −0.072 |
| constrained | +0.242 | −0.106 |
| mlm_substitution | +0.389 | −0.198 |
| expansion | +0.127 | −0.096 |

**MLM has the strongest similarity–equivalence correlation (+0.389).** Within MLM, similarity does track equivalence: variants above about 0.95 are usually the original word or a true synonym, and lower ones changed meaning. The problem is that the whole MLM distribution is shifted, with high similarity (median 0.87) and low equivalence (median 2), so most MLM variants look fine on similarity and fail on the judge.

**Expansion has the weakest (+0.127).** The judge rates most expansion variants low on equivalence whatever their similarity.

### Where the metrics disagree

**Equivalence 2 or below with similarity above 0.85: 2,178 variants**

| Strategy | n |
|:---|---:|
| mlm_substitution | 1,840 |
| constrained | 288 |
| expansion | 27 |
| llm_paraphrase | 23 |

MLM accounts for 84.5% of these. If similarity above 0.85 were the gate for training data, those 1,840 MLM variants would get through as false positives.

**Naturalness 2 or below with perplexity under 200: 1,291 variants**

| Strategy | n |
|:---|---:|
| mlm_substitution | 946 |
| constrained | 334 |
| llm_paraphrase | 11 |

MLM accounts for 73%. A substituted word can be locally probable, which is what GPT-2 rewards, while making the sentence as a whole awkward.

## Prompt revisions

A per-transform analysis of constrained rewriting found four transforms that each had a single, linguistically identifiable failure. I revised the prompts and re-scored them with the same locked judge. All four improved on the targeted dimension and none got worse elsewhere. The v1.1 prompts are in `allo/generate.py` (`CONSTRAINT_VERSION = "v1.1"`). Details in [`prompt_revisions.md`](./prompt_revisions.md).

This shows the judge is useful beyond aggregate numbers: it points to specific failures you can fix.

## What this means for allo

**The three surface-metric problems are confirmed** on the full aggregate. They are listed in the README under "Known metric problems."

**MLM needs a redesign, not prompt changes.** Options:

1. Substitute only where the context strongly constrains the word (DistilBERT's top prediction is confident and its top 5 are close synonyms).
2. Score MLM output with the judge and keep equivalence 3 or above. This costs money but would salvage the strategy.
3. Replace MLM with a constrained LLM call that produces single-word synonyms. This gives up MLM's main advantage of not needing an API.

I didn't pursue any of these here; the fix is a redesign of the strategy, which is a separate study.

**Judge as an optional metric.** A `--use-judge` flag (off by default, because of cost and latency) could add judge scores to the CSV. The runner already exists at `evaluation/studies/llm_judge_batch.py`.

**Constrained rewriting v1.1** is committed. See `prompt_revisions.md`.

## Limitations

Most important first.

**One annotator for calibration.** As above, calibration shows the judge agrees with me, not that the scores are correct.

**Anchor leakage.** Variants near the three worked examples may be pulled toward their scores.

**One judge model.** Everything was scored by `claude-haiku-4-5`. Other models would reveal which findings depend on this judge.

**No human labels on the full set.** Spot checks agree with the judge, but they weren't systematic.

**Naturalness judged without context.** Variants that only make sense after the seed, such as elliptical replies, may be underrated. This mostly affects expansion.

**One seed set.** All results come from the 117-seed set in `seed_set_methodology.md` and may not hold for longer utterances or other domains.

## Next steps

Roughly in order of value for effort:

1. **Inter-annotator agreement.** Have 2 or 3 linguistically trained annotators score 50 to 100 variants and compute Krippendorff's α among annotators and against the judge. This would do the most to strengthen the calibration.
2. **MLM redesign.** Build option 1 above and compare it with the v1.0 baseline using the judge, with success criteria set in advance: better equivalence, no loss of naturalness, and volume above a floor.
3. **Second judge model.** Run the calibration set through one or two other models, including one from another provider.
4. **Synthetic worked examples.** Replace the examples with seeds outside the evaluation set to remove anchor leakage, then re-check calibration.
5. **`--use-judge` in `evaluate.py`**, off by default.
6. **Cross-lingual calibration.** Check whether the judge's calibration holds for Spanish, Portuguese, or Italian variants, as a separate project.

## Reproducibility

**Code**
- Runner: `evaluation/studies/llm_judge_batch.py`
- Prompt: `evaluation/studies/judge_prompt.py` (`PROMPT_VERSION="v1.0-locked"`)
- Rubric: `evaluation/results/llm_judge/rubric.md`

**Data**
- Input: `evaluation/results/scoring_ranges/scoring_ranges_aggregate.csv`
- Output: `evaluation/runs/llm_judge_aggregate_v1.csv` (16,962 rows, 16,959 scored)
- Calibration: `llm_judge_calibration_v1.csv` (Day 1 predictions and judge scores)

**To rerun**

```bash
python -m evaluation.studies.llm_judge_batch \
    --input evaluation/results/scoring_ranges/scoring_ranges_aggregate.csv \
    --output evaluation/runs/llm_judge_aggregate_v1.csv
```

About $14 and 4 hours. Settings: `claude-haiku-4-5`, temperature 0, batch API and prompt caching on.

## See also

- [`prompt_revisions.md`](./prompt_revisions.md): the prompt revisions
- [`rubric.md`](./rubric.md): full rubric with worked examples
- [`scoring_ranges.md`](../scoring_ranges/scoring_ranges.md): the surface-metric study that motivated this one
- [`seed_set_methodology.md`](../../seed_set_methodology.md): the 117-seed test set
- [`volume_sweep.md`](../volume_sweep/volume_sweep.md): the earlier volume study
