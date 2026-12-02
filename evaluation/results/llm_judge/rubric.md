# LLM-as-judge rubric

This explains how I designed the rubric for judging allo's variants. The rubric itself lives in `judge_prompt.py` and is applied by `llm_judge.py`.

**Status:** locked as `PROMPT_VERSION = v1.0-locked` after calibration. Any change needs a new version and recalibration. Because the version is stored with every judgment, scores from an earlier version can't be mixed in by accident.

## Goals

1. **Measure what the surface metrics miss.** `scoring_ranges.md` found that cosine similarity drops sharply on named-entity swaps and undershoots on heavy synonymy, and that perplexity is unreliable on short and disfluent seeds. The rubric needs to be able to disagree with the surface metrics on exactly these cases.

2. **Keep the dimensions independent.** Two correlated dimensions waste judge calls. Semantic equivalence and naturalness are independent: a fluent variant can change the meaning, and an awkward one can keep it.

3. **Work for all four strategies.** The same rubric has to handle close paraphrases (mostly high equivalence) and expansion variants (mid equivalence by design).

I considered a third dimension, intent preservation, and dropped it: it tracked equivalence closely on most variants, separating the two required anchors that gave odd results on cross-domain variants, and two clear dimensions work better than three muddy ones.

## Dimension 1: Semantic equivalence

**Question:** how closely does the variant keep the seed's meaning?

| Score | Anchor |
|:-----:|:-------|
| **5** | Equivalent. Same proposition, request, or question. Swapping it for the seed would make no functional difference in any reasonable context. **Includes paraphrases that share little vocabulary but preserve identical meaning.** |
| **4** | Closely related. Same core meaning, with a minor shift in scope, specificity, emphasis, or politeness. The communicative goal is the same. |
| **3** | Adjacent. Related but meaningfully different: the action, scope, or referent has changed, but it's clearly in the same domain. |
| **2** | Loosely related. Shares some structure or topic (a verb, a noun, a question pattern) but says something substantially different. **Includes named-entity substitutions where the entity has changed.** |
| **1** | Unrelated. No meaningful connection to the seed. |

### The bolded clauses

These target the similarity metric's blind spots.

- **Row 5** tells the judge to score heavy-synonymy paraphrases as equivalent. Cosine similarity undershoots them: "play something uh relaxing" → "can you select a laid back track" scored 0.103.
- **Row 2** tells the judge where named-entity swaps go. Similarity scores them very low ("what's the capital of australia" → "what's the capital of babylon" scored 0.059), as if they were unrelated. They are structurally and topically related but refer to something else, so 2 fits better than 1.

### Expansion variants

Expansion is meant to produce adjacent intents, so its variants should land at 3 or 4. The rubric doesn't penalize that; it just places them on the scale.

## Dimension 2: Naturalness

**Question:** how natural is the variant **as a standalone English utterance**?

| Score | Anchor |
|:-----:|:-------|
| **5** | Fluent. Natural English a real speaker would say, with no grammatical or collocation problems. **Short utterances and casual register are fine if they sound natural.** |
| **4** | Slightly marked. Fluent but a little unidiomatic: an unusual word or phrasing that is still grammatical. |
| **3** | Awkward. Grammatical but stilted or mechanical. A native speaker would notice. |
| **2** | Strained. Grammatical problems or odd collocations that would make a native speaker hesitate; meaning still recoverable. |
| **1** | Broken. Ungrammatical or incoherent. |

### The bolded clause

It tells the judge to score utterances like "call mom" as 5, even though GPT-2 gives them perplexity in the tens of thousands. That inflation is an artifact of length, not a sign of unnaturalness.

### Judging the variant alone

Naturalness is judged on the variant by itself, not against the seed. "avoid the ambiguity" is fluent English and scores 5 on naturalness even though it's a strange paraphrase of "avoid the highway"; that problem belongs on the equivalence axis. Keeping them apart keeps the dimensions independent. Calibration showed the judge applied this consistently (see below).

### Awkward MLM substitutions

MLM sometimes swaps a word for a near-synonym that doesn't collocate with its neighbors, giving grammatical but unidiomatic output. These belong at 2 or 3, and this is where MLM's failure pattern shows up most clearly.

## Output format

The judge returns JSON, with each rationale before its score:

```json
{
  "semantic_equivalence_rationale": "...",
  "semantic_equivalence": <integer 1-5>,
  "naturalness_rationale": "...",
  "naturalness": <integer 1-5>
}
```

The order is deliberate. Writing the rationale first means the score follows from the reasoning; writing it second invites the model to justify a score it already picked. The rationales are also what I used for the failure analysis, since clustering them shows patterns the score distributions don't.

## Worked examples in the prompt

1. **High equivalence, high naturalness:** "remind me to call the doctor tomorrow morning" → "set a reminder to call the doctor tomorrow morning" (5/5).
2. **Low equivalence, high naturalness:** "what's the capital of australia" → "what's the capital of babylon." Fluent but a different question; shows a same-structure, different-referent variant landing at 2.
3. **High equivalence through heavy synonymy:** "turn it up" → "boost the volume would you" (5/5). Different words don't mean different meaning.

There's no example for high equivalence with low naturalness. The anchor definitions cover it, and calibration didn't show the judge mishandling that case.

### Anchor leakage

The three example seeds (IDs 12, 35, and 63 in `allo_seed_set.csv`) are also in the scoring ranges aggregate, so the judge sees the answer in the prompt and then meets the same case in the run. Calibration confirmed this for one example: row 1 of the calibration set is Example 2 verbatim, and the judge's rationale was word-for-word identical. Row 9 (Example 3 verbatim) got the same score with a different rationale, so the leakage is partial.

I kept the v1.0 examples so I could measure the leakage instead of guessing at it. The main analysis excludes exact matches to the examples from agreement, correlation, and other statistics that assume independence. Future versions should use synthetic seeds outside the 117-seed set.

## Calibration findings

I applied the rubric to 50 variants covering the metric blind spots, mid-range expansion, the low/low corner, constrained-transform failures, and more disfluent seeds. 20 were taken from examples in the scoring ranges study or built to cover the ends of the scale; 30 were sampled from the aggregate at `--n=50`. I scored them all myself before seeing the judge's scores.

**Agreement:**

| Dimension | Exact | Within ±1 | Within ±2 |
|:---|---:|---:|---:|
| Semantic equivalence | 42% | 88% | 98% |
| Naturalness | 62% | 92% | 98% |

Mean signed difference (judge minus me): equivalence −0.56, naturalness +0.20. The judge was stricter than me on equivalence and slightly more lenient on naturalness.

**Blind spots:** all 16 targeted cases came out as expected.

- Named-entity swaps: 6/6 scored equivalence 2 or below despite high naturalness
- Heavy synonymy: 6/6 scored equivalence 4 or above despite low similarity
- Short or disfluent seeds: 4/4 scored naturalness 4 or above despite perplexity over 1,000

The clearest single example is row 42, "turn it up" → "have it increased" (a passive-voice rewrite). Similarity was 0.26; I predicted equivalence 5 and the judge gave 5.

**Where the judge and I disagreed:** ten variants differed by 2 or more points, in two patterns.

1. *Standalone vs in-context naturalness.* The judge followed the standalone framing; I sometimes marked a variant down for sounding odd as a paraphrase of its seed. That's my reading drifting from the rubric, not a rubric bug.
2. *Strict vs loose equivalence.* The judge treated factual changes (Wednesday → Thursday, rain → cloudy) as real equivalence drops; I sometimes counted them as the same intent. In row 37 I missed a factual change the judge caught, which suggests it is reasoning rather than echoing my labels.

I recorded these as findings rather than changing the rubric. The locked rubric went into the full run with both readings documented.

## Scope and limitations

The judge isn't validated against human annotation. The study is comparative: does the judge disagree with the surface metrics where the scoring ranges study predicted, and do prompt revisions aimed at judge-identified failures move the judge's scores as expected? Judge data alone can answer both.

All calibration predictions are mine. They are judgments, not ground truth, so calibration measures agreement with me, not correctness; row 37 shows at least one of my predictions was wrong.

Next steps are a second human annotator on 50 to 100 variants and a second judge model. This study uses one judge (`claude-haiku-4-5`, temperature 0) for cost and reproducibility.

I used a Claude model as judge because the main generator in the aggregate is `gpt-4o-mini`, and OpenAI judges have shown a measurable preference for OpenAI-generated text.
