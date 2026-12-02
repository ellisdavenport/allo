# Volume sweep: how output scales with --n

This study measures how many variants each strategy actually produces as `--n` increases.

## Method

I ran the full pipeline on the 117 seeds in `evaluation/allo_seed_set.csv` at six values of `--n` (5, 10, 20, 50, 80, 100): 2,808 `(seed, n, strategy)` observations. All runs used the defaults: temperature 0.9, expansion on, `gpt-4o-mini`.

The seeds cover 12 domains, 7 syntactic types, and 3 length labels (63 short, 34 medium, 20 long). Word counts by label are 2 to 9 for short, 7 to 12 for medium, and 13 to 20 for long.

Scripts in `evaluation/studies/`:

- `volume_sweep.py` runs allo for each `(seed, n)` and writes the aggregate table
- `volume_sweep_analysis.ipynb` produces the tables and figures here

The raw aggregate (`volume_sweep_aggregate.csv`) and per-seed CSVs are in `evaluation/runs/`, which is gitignored. The summary table and figures are in `evaluation/results/volume_sweep/`.

## Output by strategy

Mean variants per seed:

| `--n` | llm_paraphrase | constrained | mlm_substitution | expansion | total |
|------:|---------------:|------------:|-----------------:|----------:|------:|
|     5 |              5 |          15 |                5 |         5 |    30 |
|    10 |             10 |          15 |               10 |         5 |    40 |
|    20 |             19 |          14 |               20 |         5 |    58 |
|    50 |             44 |          44 |               45 |        12 |   145 |
|    80 |             67 |          44 |               59 |        20 |   190 |
|   100 |             80 |          44 |               65 |        25 |   214 |

![Strategy scaling across --n](scaling_curves.png)

Each strategy scales differently:

- **Constrained rewriting** plateaus at about 14.5 below `--n = 45` and about 43.6 from 50 up. That follows from `n_per_constraint = min(3, n_per_strategy // 15)`: one variant per transform until 45, then three. 15 transforms × 3 = 45, matching the ceiling.
- **LLM paraphrasing and MLM substitution** track `--n` up to 50 and then fall behind. At 100 they return about 80% and 65% of the request. That average hides a strong length effect, covered below.
- **Expansion** follows its `max(5, n // 4)` schedule: about 5 variants up to `--n = 20`, then rising linearly.

Full summary: `scaling_summary.csv`.

## MLM has a hard ceiling set by seed length

MLM masks each content word and takes DistilBERT's top predictions, so its output is capped by the number of maskable positions times the valid candidates at each. Short seeds have fewer positions.

![MLM substitution ceiling by utterance length](mlm_ceiling_by_length.png)

| length | seeds | `--n=50` | `--n=80` | `--n=100` |
|:-------|------:|---------:|---------:|----------:|
| short  |    63 |     41.2 |     47.7 |      47.9 |
| medium |    34 |     49.4 |     69.1 |      74.7 |
| long   |    20 |     50.0 |     80.0 |      99.7 |

Short seeds top out around 48 whatever `--n` is: the mean is flat from 80 to 100 and the median holds at 48 to 50. Medium seeds top out later, around 75. Long seeds show no ceiling within `--n ≤ 100`; the median is 100, and 17 of the 20 returned exactly 100.

This is a property of the seed. You can't get more MLM variants than the utterance has room for.

## LLM paraphrasing falls short for a different reason

At `--n = 100`, LLM paraphrasing returns about 80% of the request. My first guess was that batching 10 at a time was producing duplicates across batches, but the breakdown by length points elsewhere.

![LLM paraphrase efficiency by utterance length](llm_ceiling_by_length.png)

| length | seeds | `--n=50` | `--n=80` | `--n=100` |
|:-------|------:|---------:|---------:|----------:|
| short  |    63 |      83% |      76% |       71% |
| medium |    34 |      92% |      89% |       86% |
| long   |    20 |      98% |      98% |       97% |

Long seeds get nearly everything they ask for at `--n = 100` (median 98). Short seeds level off at 71%. This is a limit of content, not mechanics: there aren't 100 distinct natural ways to say "turn it up" or "track my run."

The share of (seed, `--n`) pairs that returned exactly `--n` paraphrases drops as `--n` rises: 100% at 5 and 10, 58% at 20, 14% at 50, 7% at 80, and under 3% at 100. Short seeds account for most of the shortfall.

## Two constrained transforms struggle at high --n

At `--n ≤ 20` each transform produces one variant per seed. Most comply on nearly every seed: five (`conditional`, `confirmation_seeking`, `modal_should`, `hedged_request`, `reason_added`) reach 100%, and all but two exceed 97%. The exceptions are `polar_question` (79%) and `abbreviated_spoken` (88%), the same two that struggle most at high `--n`.

At `--n ≥ 50` each transform should produce three variants, and compliance drops further for some.

![Constrained rewriting: per-transform compliance at high --n](transform_compliance.png)

| transform | compliance (count == 3) |
|:----------|------------------------:|
| abbreviated_spoken | 72% |
| polar_question | 75% |
| modal_would | 89% |
| indirect_need | 91% |
| passive_voice | 93% |
| polite_imperative | 94% |
| conditional | 97% |
| modal_should | 98% |
| negative_framing | 98% |
| emphatic | 98% |
| progressive_desire | 99% |
| time_framed | 100% |
| reason_added | 100% |
| hedged_request | 100% |
| confirmation_seeking | 100% |

Two fall below 80%:

- **`abbreviated_spoken`** asks for a shorter, more casual form. Compliance at high `--n` is 100% on long seeds, 72% on medium, and 62% on short. Short seeds don't leave room for three different shortenings, so the model usually returns one or two (95% of failures are a count of 1 or 2, not 0). Register doesn't explain it: formal seeds actually complied most (86%, vs 67% colloquial and 72% neutral), though there are only 36 formal observations.
- **`polar_question`** asks for a yes/no question, and fails on seeds that are already questions. At low `--n`, 88% of polar-question seeds and 41% of wh-question seeds produced nothing for this transform, against 1% or less for every other type. Across the sweep it produced zero variants 77 times, 95% of them on polar or wh-question seeds.

The four transforms at 100% all add content (`reason_added`, `time_framed`, `hedged_request`, `confirmation_seeking`) rather than restructure the seed, so there are always three different ways to do them.

The LLM judge later showed that compliance and quality are different things: `polar_question` and `abbreviated_spoken` turned out to be among the best transforms by quality. See `llm_judge/prompt_revisions.md`.

## Open question: disfluencies and LLM yield

10 seeds are tagged with `speech_phenomena` (filled pauses, false starts, self-corrections, repetitions). Both long seeds with tags (IDs 106 and 111) were near the bottom of the long-seed LLM paraphrase results at `--n = 100`; seed 111 ("can you um turn off the lights...") returned 87, the lowest of any long seed.

Two seeds can't support a claim. One hypothesis is that the model has to choose between keeping and normalizing the disfluency, which splits its output and lowers the number of distinct variants. Testing it would need a sub-study with more disfluent seeds matched to clean seeds of the same length.

## Follow-ups

1. Replace the rough volume estimates in the `generate_variants()` docstring (e.g. "n=50: ~150 variants") with the measured table.
2. Replace the README's claim that MLM "plateaus around 30" with the measured length-dependent ceilings. (Done.)
3. Document in the README that `--n` efficiency depends on length: 100 paraphrases of a 3-word seed returns about 70. (Done.)
4. List `abbreviated_spoken` and `polar_question` as known limitations. (Done.)
5. Keep constraint customization on the planned-work list, so transforms can be turned off for seed types where they always fail (e.g. `polar_question` on questions).

## Files

- `scaling_curves.png`: output by strategy across `--n`
- `mlm_ceiling_by_length.png`: MLM ceiling by length
- `llm_ceiling_by_length.png`: LLM paraphrase efficiency by length
- `transform_compliance.png`: constrained compliance by transform
- `scaling_summary.csv`: mean, median, p25, p75, min, max by `--n` and strategy

Everything is produced by `evaluation/studies/volume_sweep_analysis.ipynb` and regenerates when the notebook is rerun.
