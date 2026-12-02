# Scoring ranges: similarity and perplexity by strategy

This study measures the similarity and perplexity distributions for each of allo's four strategies. It is the basis for the README's score guidance and identifies three problems with the scoring metrics that matter when setting filter thresholds.

## Method

I analyzed 16,962 variants from the volume sweep run at `--n = 50` across 117 seeds. `--n = 50` is the smallest value at which every strategy runs at full capacity: constrained rewriting hits its ceiling of 3 per constraint, MLM is unrestricted on medium and long seeds, LLM paraphrasing is still at 88% efficiency, and expansion produces 12 variants per seed.

All runs used the defaults: temperature 0.9, expansion on, `gpt-4o-mini`. Similarity uses `all-MiniLM-L6-v2` and perplexity uses GPT-2.

Scripts in `evaluation/studies/`:

- `scoring_ranges.py` combines the per-(seed, n) CSVs from the volume sweep into one variant-level table
- `scoring_ranges_analysis.ipynb` produces the tables and figures here

The aggregate is at `evaluation/results/scoring_ranges/scoring_ranges_aggregate.csv`, with the figures and summary CSV alongside it.

Two caveats:

- **Temperature.** These distributions are for temperature 0.9 only.
- **Length.** GPT-2 perplexity is higher on shorter sequences, so differences in variant length partly confound comparisons across strategies.

## Distributions by strategy

| strategy | n | metric | p25 | median | p75 | p95 |
|:---|---:|:---|---:|---:|---:|---:|
| llm_paraphrase | 5154 | similarity | 0.74 | 0.83 | 0.89 | 0.94 |
| constrained | 5144 | similarity | 0.82 | 0.89 | 0.93 | 0.98 |
| mlm_substitution | 5275 | similarity | 0.77 | 0.87 | 0.94 | 0.99 |
| expansion | 1389 | similarity | 0.52 | 0.64 | 0.75 | 0.85 |
| llm_paraphrase | 5154 | perplexity | 68 | 123 | 254 | 911 |
| constrained | 5144 | perplexity | 60 | 99 | 186 | 661 |
| mlm_substitution | 5275 | perplexity | 89 | 153 | 312 | 1175 |
| expansion | 1389 | perplexity | 86 | 154 | 328 | 1188 |

![Headline distributions](headline_distributions.png)

The three paraphrase strategies have similarity medians of 0.83 to 0.89; expansion is at 0.64, as intended. Perplexity medians fall between 99 and 154, normal for GPT-2 on natural English. Constrained is the most fluent by median (99), MLM and expansion the least (153, 154), and LLM paraphrasing in between (123).

I report medians, IQR, and p95 because perplexity is heavily right-skewed (disfluent seeds produce values in the tens of thousands), so means are misleading for threshold-setting.

## By utterance length

The volume sweep showed each strategy behaves differently on short and long seeds. The scores show the same pattern.

![Similarity by length](similarity_by_length.png)

Median similarity:

| strategy | short | medium | long |
|:---|---:|---:|---:|
| constrained | 0.856 | 0.898 | 0.922 |
| expansion | 0.627 | 0.661 | 0.664 |
| llm_paraphrase | 0.808 | 0.832 | 0.856 |
| mlm_substitution | 0.812 | 0.890 | 0.951 |

Similarity rises with length for every strategy: most for MLM (0.81 to 0.95), about 0.05 for constrained and LLM paraphrasing, and least for expansion (0.63 to 0.66).

![Perplexity by length](perplexity_by_length.png)

Median perplexity:

| strategy | short | medium | long |
|:---|---:|---:|---:|
| constrained | 109.5 | 103.2 | 79.4 |
| expansion | 185.6 | 140.6 | 122.0 |
| llm_paraphrase | 148.7 | 116.8 | 92.4 |
| mlm_substitution | 210.8 | 158.2 | 96.6 |

Perplexity falls with length for every strategy, as expected: shorter sequences give GPT-2 less context, so per-token loss is higher.

**What this means for filtering:** a flat threshold removes far more short-seed output than long-seed output, whichever strategy produced it. That's true of `--filter-min-similarity 0.80` and `--filter-max-perplexity 200` alike. Neither is a quality signal on its own.

## Similarity thresholds

These numbers support the thresholds in the README.

![Strategy separation](strategy_separation.png)

Share of each strategy below each cutoff:

| strategy | <0.55 | <0.65 | <0.70 |
|:---|---:|---:|---:|
| llm_paraphrase | 4.5% | 11.5% | 17.0% |
| constrained | 1.1% | 3.6% | 6.9% |
| mlm_substitution | 5.0% | 11.2% | 16.2% |
| expansion | 28.9% | 51.2% | 63.7% |

**0.55 with expansion on** sits in the gap between expansion's peak (around 0.65) and the paraphrase strategies (mostly above 0.8). It removes 29% of expansion and keeps 95 to 99% of paraphrase-class variants.

**0.70 without expansion** removes 17% of LLM paraphrases and 16% of MLM variants, about one in six. That's fine if you want strict paraphrases, but more than you'd expect from a loose filter.

**0.65 with expansion on** removes 51% of expansion and keeps 88% of paraphrase-class variants, a middle option for cutting more of expansion's fringe.

## The extreme perplexity tail comes mostly from two seeds

Maximum perplexity per strategy ranges from 54,385 to 613,649. These are isolated outliers, not a gradual tail, and they would distort any mean.

- Perplexity above 500: **1,885 variants (11.1%)**
- Above 1,000: **804 (4.7%)**
- Above 10,000: **55 (0.3%)**

Of the 55 above 10,000, **47 (85%) come from two seeds**: `play something uh relaxing` (26) and `call call mom` (21). Both reflect how GPT-2 behaves, not bad variants:

- **`call call mom`** has a repeated word. Variants that fix the repetition, such as "call mom" from `constrained:abbreviated_spoken`, score perplexity of 61,611 despite similarity of 0.94.
- **`play something uh relaxing`** has a filled pause. MLM variants that keep the "uh" and change another word, such as "play your uh relaxing," score up to 87,759.

On that seed, variants that keep the filler score 83× higher perplexity than variants that drop it, the largest such gap in the aggregate. If your seeds include filled pauses or other disfluencies, don't trust perplexity on them; check them separately instead of applying one threshold.

**For `--filter-max-perplexity`:** a threshold of 500 removes 11% of all variants, and they cluster on short and disfluent seeds rather than on bad output. Check what a threshold removes before using it.

## Three metric problems

The aggregate shows three cases where the metrics give misleading scores. They aren't bugs; they're properties of the models that a varied seed set exposes. Each is backed by examples, with any proposed fix labeled as a hypothesis.

### Similarity drops sharply on named-entity swaps

When MLM masks a named entity or a content noun, it can produce a valid sentence that refers to something else, and similarity drops accordingly. 17 MLM variants (0.3% of MLM output) score below 0.30, almost all of this kind:

- 0.059: `what's the capital of australia` → `what's the capital of babylon`
- 0.184: `can i get a refund` → `can i get a clue`
- 0.185: `avoid the highway` → `avoid the ambiguity`
- 0.231: `who directed the godfather` → `who directed the episodes`
- 0.242: `what is the best movie of all time` → `what is the best drummer of all time`

The embedding is correctly reporting a change in meaning; MLM made a contextually valid substitution. If your seeds contain named entities, expect a long low-similarity tail. I plan to address this in the MLM redesign.

### Similarity undershoots on heavy synonymy

A few LLM paraphrases score far below the rest, some under 0.30, despite being good. They keep the meaning with almost entirely different words, and `all-MiniLM-L6-v2` doesn't recognize the match:

- 0.103: `play something uh relaxing` → `can you select a laid back track`
- 0.222: `turn it up` → `can you increase the volume`
- 0.227: `play something uh relaxing` → `i'd love to hear something easygoing`
- 0.235: `turn it up` → `boost the volume would you`
- 0.240: `skip this song` → `can we hear something else instead`

Any similarity floor will drop a few good paraphrases like these.

**Hypothesis:** a larger embedding model such as `all-mpnet-base-v2`, trained on more paraphrase data, may handle synonymy better. The cost is speed and local footprint, which is partly why I chose MiniLM. Both should be benchmarked on human-judged paraphrase pairs before switching.

### Perplexity is unreliable on disfluent seeds

GPT-2 was trained on web text and works as a fluency proxy for clean, written-style utterances. Seeds with speech disfluencies (repeated words, filled pauses) break that.

`call call mom` has a repeated word, and variants that fix it score extremely high:

- `call mom`: similarity 0.94, perplexity 61,611
- `phone call mom`: 0.96, 16,114
- `always call mom`: 0.87, 17,908

These are acceptable variants from three different strategies (constrained, MLM, LLM paraphrase). I can't tell from this data whether the inflation comes from length, from the variants falling outside GPT-2's training distribution, or both.

For the three seeds with filled pauses, the penalty for keeping the filler depends heavily on length:

| seed | keep/drop ratio | keep median ppl | drop median ppl |
|:---|---:|---:|---:|
| "um remind me to call the doctor tomorrow morning" | 1.9× | 179 | 93 |
| "can you um turn off the lights..." | 2.1× | 87 | 42 |
| "play something uh relaxing" | 83.2× | 54,604 | 656 |

On long seeds the penalty is modest; on the short one it is enormous. This is the strongest evidence in the data that GPT-2 underrepresents spoken disfluencies, especially in short utterances with little context.

This is a limit of the metric, not of generation: the variants are sound and come from several strategies. GPT-2 perplexity is a reasonable fluency proxy for clean NLU seeds, but treat it with caution, or ignore it, on seeds with disfluencies.

**Hypothesis:** a language model trained on more conversational text would probably handle disfluencies better, and length-normalized perplexity might reduce the short-utterance effect. Both are worth testing.

**For now:** filtering aggressively on perplexity is risky. Check what gets removed at your threshold first.

## Follow-ups

Done:

1. The README's score-distribution section uses these medians, IQRs, and p95 values.
2. The README lists the three metric problems; this document holds the evidence.

Still to do:

3. Document length sensitivity in both metrics in the README.
4. Mention 0.65 in the README as a stricter similarity floor with expansion on.
5. Add the filled-pause effect and the `call mom` example to the perplexity docstring in `evaluate.py`.

## Files

- `headline_distributions.png`: similarity and perplexity boxplots by strategy
- `similarity_by_length.png`: similarity by strategy and length
- `perplexity_by_length.png`: perplexity by strategy and length (log scale, capped at p99)
- `strategy_separation.png`: similarity histograms by strategy with the README thresholds
- `scoring_summary.csv`: summary statistics by strategy and metric

Everything is produced by `evaluation/studies/scoring_ranges_analysis.ipynb` and regenerates when the notebook is rerun.
