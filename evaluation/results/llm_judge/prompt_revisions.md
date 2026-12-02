# Constrained-rewriting prompt revisions

This study revises four of allo's constrained-rewriting transforms to fix failures found by the LLM-as-judge evaluation (`llm_judge.md`), then checks the revised prompts (v1.1) with the same locked judge. For the judge method and the results across all strategies, see [`llm_judge.md`](./llm_judge.md).

**Summary.** Four of the fifteen v1.0 transforms had systematic failures, each with a specific linguistic cause. The v1.1 revisions improved all four on the targeted dimension without hurting the other one. The biggest gains were `negative_framing` equivalence (+0.42 mean, −19.2pp failure rate) and `time_framed` naturalness (+0.53 mean, −10.5pp failure rate).

## Background

Constrained rewriting applies fifteen named syntactic transforms (`polar_question`, `hedged_request`, `passive_voice`, etc.) through the LLM at low temperature. I wrote the v1.0 prompts from linguistic intuition, without testing which transforms work with which seed types.

The judge scored 16,962 variants at `--n=50`. Breaking out the ~5.2K constrained variants by transform showed wide variation:

| Transform | n | Mean equiv | Mean natural | %eq≤2 | %nat≤2 |
|:---|---:|---:|---:|---:|---:|
| indirect_need | 340 | 4.46 | 4.49 | 0.6% | 0.6% |
| abbreviated_spoken | 312 | 4.44 | 4.82 | 1.9% | 0.3% |
| confirmation_seeking | 351 | 4.30 | 3.55 | 1.7% | 12.8% |
| polite_imperative | 344 | 4.28 | 4.03 | 7.8% | 6.4% |
| polar_question | 318 | 4.12 | 4.75 | 11.0% | 0.3% |
| passive_voice | 343 | 4.11 | 3.00 | 10.2% | **36.2%** |
| emphatic | 349 | 3.87 | 3.97 | 5.7% | 4.6% |
| hedged_request | 351 | 3.72 | 3.94 | 6.6% | 10.5% |
| conditional | 351 | 3.72 | 3.91 | 10.8% | 9.4% |
| modal_would | 336 | 3.69 | 3.75 | 22.6% | 11.0% |
| reason_added | 351 | 3.61 | 4.12 | 6.0% | 4.6% |
| progressive_desire | 349 | 3.50 | 4.15 | 11.5% | 5.7% |
| modal_should | 348 | 3.46 | 3.49 | **23.3%** | 12.6% |
| time_framed | 351 | 3.15 | 4.01 | **19.7%** | 12.5% |
| negative_framing | 349 | 2.82 | 3.64 | **43.8%** | 11.2% |

I chose `negative_framing`, `modal_should`, `passive_voice`, and `time_framed`. This wasn't purely by score: `modal_would` fails on equivalence about as often as `modal_should` (22.6% vs 23.3%), and `confirmation_seeking` fails on naturalness slightly more often than `time_framed` (12.8% vs 12.5%). The difference was that when I read the judge's rationales for the failures, the four I chose each had one clear cause. The others (`modal_would`, `confirmation_seeking`, `progressive_desire`, `conditional`) failed for several unrelated reasons, so I left them for later.

The four causes:

- **`negative_framing` reverses the meaning** instead of negating while keeping the intent. It failed 93% of the time on wh-questions: "what's the weather" became "isn't the weather" (meaningless) or "don't tell me the weather" (the opposite).
- **`modal_should` turns questions into statements.** 79% failure on wh-questions: "what time is it" became "the time should be checked."
- **`passive_voice` produces "be gotten" and "be had"** when the main verb doesn't passivize in modern English.
- **`time_framed` adds time to things that don't vary with time:** "what's the capital of australia for the night."

These are systematic mismatches between a transform and a seed type, not random noise.

The volume sweep had flagged `polar_question` and `abbreviated_spoken` for low compliance at high `--n`. The judge shows they are actually two of the best transforms. The volume sweep measured compliance with a regex on the first word, which is a different thing from quality.

## Method

**Seeds.** The full 117-seed set (`allo_seed_set.csv`; see `seed_set_methodology.md`), no subsampling.

**Generation.** `gpt-4o-mini` at temperature 0.4, 3 variants per (seed, transform) pair. Same model and settings as v1.0, so score changes come from the prompts.

**Judging.** `claude-haiku-4-5` at temperature 0, prompt `v1.0-locked`, the same configuration as the main run. Rubric in `rubric.md`.

**Success criteria, set before generation:**

> Targeted dimension must show a visible rightward shift in CDF at p25 and median. Non-targeted dimension must not show a leftward shift greater than within-condition noise. Numeric defaults if effects are ambiguous: targeted dimension ≥0.3 median Likert improvement, non-targeted no greater than 0.1 median degradation.

**Versioning.** `CONSTRAINT_VERSION` in `allo/generate.py` moved from v1.0 to v1.1. Variants record it in a `constraint_version` column.

**Cost.** $0.50 for generation and under $3 for judging.

## The revisions

All four revised prompts describe the transform in terms of what the utterance does rather than its syntax, and say which seed types the transform applies to. Three of the four tell the model to return `TRANSFORM_NOT_APPLICABLE` when the transform doesn't fit, and the generator drops those lines.

I put the applicability check in the prompt instead of in Python because the conditions are pragmatic (what the utterance is doing), not something seed metadata can capture.

### negative_framing (target: equivalence)

**v1.0:** "Rewrite using a negative construction (e.g. 'don't forget to...', 'make sure not to...', 'avoid...')"

**v1.1:**
> Rewrite the utterance using a negation that preserves its actionable intent — the variant must request the same outcome as the utterance, not the opposite. For example: 'turn off the lights' → 'don't leave the lights on'; 'remind me to call the doctor' → 'don't let me forget to call the doctor'. This transform applies when the utterance expresses an action the addressee should take or avoid. It does not apply to utterances that ask for information ("what's the temperature"), describe states without requesting action ("i'd like the thermostat at 68"), are already negated ("don't send that email yet"), or are too fragmentary to negate coherently ("lights off"). When the transform doesn't apply, return the literal string TRANSFORM_NOT_APPLICABLE on its own line.

**Why it failed:** the model read "negation" as flipping polarity. The revision defines the transform by the action requested, gives examples that keep the intent, and lists the speech acts it doesn't apply to.

### modal_should (target: equivalence)

**v1.0:** "Rewrite using 'should' as the main modal verb"

**v1.1:**
> Rewrite using 'should' as the main modal verb while preserving the utterance's speech act. If the utterance is a question, the variant must remain a question (e.g. 'what's the temperature set to' → 'what should the temperature be set to'). If the utterance is an imperative, express what should happen (e.g. 'turn off the lights' → 'the lights should be turned off'). Do not convert questions into declarative statements.

**Why it failed:** v1.0 turned questions into "should" statements. The revision requires keeping the speech act and gives an example for questions and for imperatives. There's no skip rule; the transform should apply to most seeds.

### passive_voice (target: naturalness)

**v1.0:** "Rewrite in passive voice"

**v1.1:**
> Rewrite in passive voice using a natural English passive construction. Prefer 'have X done', 'get X done', or standard 'be X-ed' depending on which sounds most idiomatic in context. If the utterance's main verb resists passive voice in modern English — particularly 'get' used as a main verb (as in 'how hot is it going to get'), 'have' in its possessive sense, or modal verbs — return the literal string TRANSFORM_NOT_APPLICABLE on its own line. Do not produce constructions like 'be gotten', 'be had', or 'be should'.

**Why it failed:** v1.0 applied "be + past participle" to every verb. The revision allows the causative "have X done" and "get X done" and names the verbs that don't passivize.

### time_framed (target: naturalness, then equivalence)

**v1.0:** "Add a temporal context (e.g. 'in the morning', 'before dinner', 'for the night')"

**v1.1:**
> Add a specific temporal context that situates when an action, request, or state should occur. For example: 'turn off the lights' → 'turn off the lights before I leave'; 'remind me to take my medication' → 'remind me to take my medication right after breakfast'. This transform applies when the utterance describes something that varies over time. It does not apply to factual queries about static information — geographic facts, historical events, biographical facts, or other atemporal content. For example, adding 'for the night' to 'what's the capital of australia' produces nonsense because capitals don't vary by time of day. When the transform doesn't apply, return the literal string TRANSFORM_NOT_APPLICABLE on its own line.

**Why it failed:** v1.0 added time phrases without checking whether they made sense. The revision limits the transform to things that vary over time and includes the failing example.

### Code changes

The filter is one line in `generate_constrained_variants()`:

```python
lines = [l for l in lines if l != TRANSFORM_NOT_APPLICABLE_SENTINEL]
```

It requires an exact match. Variants (lowercase, trailing punctuation) pass through and show up as bad output downstream, so they are visible rather than silently dropped.

I also added an optional `constraints` parameter so study scripts can run a subset of `SYNTACTIC_CONSTRAINTS`; the validation run used it to run only these four.

## Results

v1.1 produced 1,029 variants for the four transforms, against 1,391 in v1.0. The 362 fewer variants are the skipped (seed, transform) pairs.

### By transform

Distributions are in `equivalence_distributions.png` and `naturalness_distributions.png`.

| Transform | n_v10 | n_v11 | Δ mean eq | Δ %eq≤2 | Δ mean nat | Δ %nat≤2 | Δ clean rate |
|:---|---:|---:|---:|---:|---:|---:|---:|
| negative_framing | 349 | 219 | **+0.42** | **−19.2pp** | −0.06 | +2.5pp | +7.3pp |
| modal_should | 348 | 347 | +0.17 | −3.7pp | +0.12 | +0.0pp | +4.7pp |
| passive_voice | 343 | 221 | +0.13 | −3.0pp | **+0.18** | **−5.8pp** | +7.3pp |
| time_framed | 351 | 242 | +0.18 | **−12.6pp** | **+0.53** | **−10.5pp** | +5.9pp |

Clean rate = share rated 4 or higher on both dimensions.

### Against the success criteria

**CDF shift at p25 and median on the targeted dimension:** met for all four.

**Numeric fallback (+0.3 or more):** met for `negative_framing` (+0.42) and `time_framed` (+0.53); not met for `modal_should` (+0.17) or `passive_voice` (+0.18). The numeric fallback only applied if the effects were ambiguous. For these two, the failure rates and the direction of the shift are consistent with the primary criterion, so I don't consider them ambiguous.

**No degradation on the other dimension:** met for all four. The largest drop was `negative_framing` naturalness at −0.06, under the 0.1 threshold.

### Skip rates

`skip_rates_heatmap.png` shows skip rates by transform and syntactic type.

- `negative_framing`: 100% of wh-questions, 69% of polar questions, 33% of declaratives, 8% of imperatives, 12% of indirect requests
- `time_framed`: 100% of wh-questions, 50% of polar questions, 0.6% of imperatives, 7% of indirect requests
- `passive_voice`: 84% of wh-questions, 52% of polar questions, 17% of imperatives, 21% of indirect requests
- `modal_should` (no skip rule): 5% of wh-questions, 0% elsewhere

The 8% skip rate on `negative_framing` imperatives wasn't required by the prompt. Seeds like "set a timer for twenty minutes" have no natural negation that keeps the intent, and the model declined instead of forcing one.

### Where the v1.0 failures went

Splitting the change by syntactic type into still failing, now skipped, and now succeeding:

- **`negative_framing` on wh-questions:** 93.3% failure → 0.0%, all skipped.
- **`time_framed` on wh-questions:** 38.7% → 0.0%, all skipped.
- **`modal_should` on wh-questions:** 78.7% → 53.5%, only 5% skipped. Improved, but this is the largest remaining failure (see below).
- **`passive_voice` on polar and wh-questions:** failures mostly became skips, and the variants it still produces are better than v1.0's.

## Remaining problems

v1.1 ships as is, with three known issues.

### modal_should still changes the kind of question

53.5% of `modal_should` variants on wh-questions still score 2 or below on equivalence. They keep the question form, as required, but turn a factual question into a normative one:

- "what time does the sun set tonight" → "what time should the sun be set tonight"
- "is robin williams still alive" → "should robin williams be alive?"
- "what's playing right now" → "what should currently be on air right now"

The revision fixed the speech act but not the modality. A v1.2 could require a deontic reading of "should" that leaves the question factual, but it would only affect some wh-questions, so I've deferred it.

### negative_framing naturalness slipped slightly

Mean naturalness fell 0.06 and the share at 2 or below rose 2.5pp. Both are under the thresholds, but they go the wrong way. The remaining variants are harder cases, where keeping the intent takes a more contorted negation than v1.0's simple polarity flip. I'll accept that for a 19.2pp drop in equivalence failures.

### negative_framing on embedded declaratives

Failures rose from 22.2% to 26.7%, but on a small sample (18 expected, 15 produced after a 17% skip rate), so this may be noise. If it's real, it suggests embedded declaratives expressing desire or need should also be skipped and the current rules miss them. Worth rechecking at higher volume.

## Changes to allo

v1.1 replaces v1.0 in `allo/generate.py`:

1. The four `SYNTACTIC_CONSTRAINTS` entries use the revised prompts.
2. `CONSTRAINT_VERSION = "v1.1"` is added.
3. `generate_constrained_variants()` takes an optional `constraints` parameter and drops `TRANSFORM_NOT_APPLICABLE` lines.

The other eleven transforms are unchanged. Constrained output at `--n=50` is about 27% smaller than in v1.0 because of the skips.

To compare v1.0 and v1.1 by `constrained_transform`, match on `constraint_version` or on the source file.

## Reproducibility

- **Generation:** `python -m evaluation.studies.prompt_revisions --output evaluation/runs/prompt_revisions_v1_1_variants.csv`
- **Judging:** `python -m evaluation.studies.llm_judge_batch --input evaluation/runs/prompt_revisions_v1_1_variants.csv --output evaluation/runs/prompt_revisions_v1_1_judged.csv`
- **Analysis:** `evaluation/studies/prompt_revisions_analysis.ipynb`

Outputs in `evaluation/results/llm_judge/`:

- `equivalence_distributions.png`: Likert distributions by transform
- `naturalness_distributions.png`: same, for naturalness
- `skip_rates_heatmap.png`: skip rates
- `failure_rate_comparison.png`: failure rates before and after
- `prompt_revisions_summary.csv`: summary statistics by transform

## See also

- [`llm_judge.md`](./llm_judge.md): rubric, calibration, and results for all strategies
- [`rubric.md`](./rubric.md): full rubric with examples
- [`seed_set_methodology.md`](../../seed_set_methodology.md): the 117-seed test set
- [`scoring_ranges.md`](../scoring_ranges/scoring_ranges.md): the surface-metric study on the same seeds
- [`volume_sweep.md`](../volume_sweep/volume_sweep.md): the earlier study whose compliance findings this one revises
