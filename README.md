# allo

allo is a CLI and Streamlit app that generates and scores variants of a seed utterance. I built it for NLU training data augmentation and coverage repair, but it also works for robustness testing, query expansion, prompt sensitivity analysis, and paraphrase datasets.

The name comes from the linguistic prefix *allo-*, a variant realization of an underlying form (as in *allophone*, *allomorph*).

I wrote the code with Claude Code. The design, evaluation studies, and analysis are mine.

## What it does

Given a seed such as `turn off the lights`, allo generates variants with four strategies, scores each one for semantic similarity and fluency, and writes a CSV for human review.

The repo also includes an evaluation framework: a stratified 117-seed test set and three studies (volume sweep, scoring ranges, LLM-as-judge). See [Evaluation](#evaluation).

## Generation strategies

Each strategy produces a different kind of variation.

**LLM paraphrasing** (OpenAI or Anthropic) is the main source of volume. Large requests are split into batches of 10 independent API calls instead of one long prompt, so each batch samples fresh and output stays diverse.

**Constrained syntactic rewriting** sends the LLM one of 15 named structural transforms at a fixed temperature of 0.4, so it follows the transform instead of paraphrasing loosely. The transforms fall into four groups:

- *Illocutionary force:* polar question, polite imperative, indirect need
- *Modality and conditionality:* hedged request, conditional, modal would, modal should
- *Voice and framing:* passive voice, negative framing, progressive desire
- *Pragmatic variation:* time framed, reason added, abbreviated spoken, emphatic, confirmation seeking

In v1.1 I revised four of them (`negative_framing`, `modal_should`, `passive_voice`, `time_framed`) to add applicability checks and fix failures the LLM judge found. See `prompt_revisions.md`.

**Contextual MLM substitution** masks each content word and takes DistilBERT's top predictions. Because DistilBERT sees the whole sentence, *turn* in *turn off the lights* yields *switch*, *flip*, and *shut*, not *rotate* or *bend*.

**Semantic expansion** generates related but different utterances: a different scope, degree, or action in the same domain (*dim the lights*, *turn off the bedroom light*, *close the blinds*). These are not paraphrases and score lower on similarity by design. Review them separately before using them as training data.

## Scoring

**Semantic similarity:** cosine similarity between seed and variant embeddings from `all-MiniLM-L6-v2`, from 0 to 1.

**Perplexity:** GPT-2 perplexity as a fluency proxy; lower is more natural. It is length-sensitive, so compare variants of the same seed rather than using absolute cutoffs.

**Lexical diversity (TTR):** unique word types divided by total tokens across the batch. Variants share the seed's core vocabulary, so TTR is moderate even for a diverse batch. Compare it across runs.

Nothing is filtered by default. Optional thresholds are available as CLI flags and in the UI.

### Known metric problems

- **Named entity swaps tank similarity.** MLM can turn *what's the capital of australia* into *what's the capital of babylon*. The low score is correct, but expect a low-similarity tail on seeds with named entities.
- **Similarity undershoots on heavy synonymy.** *play something relaxing* → *select a laid back track* is a good paraphrase that scores low.
- **Perplexity is unreliable on short or disfluent seeds.** GPT-2 scores utterances of 3 words or fewer, and ones with *uh* or *um*, very high even when they are natural.

Details in `evaluation/results/scoring_ranges/scoring_ranges.md`.

## Choosing filter thresholds

`--filter-min-similarity` drops variants below a similarity score; `--filter-max-perplexity` drops variants above a perplexity score.

Percent of variants each similarity floor removes (117 seeds, `--n=50`):

| threshold | llm_paraphrase | constrained | mlm_substitution | expansion |
|:---|---:|---:|---:|---:|
| 0.55 | 4.5% | 1.1% | 5.0% | 28.9% |
| 0.65 | 11.5% | 3.6% | 11.2% | 51.2% |
| 0.70 | 17.0% | 6.9% | 16.2% | 63.7% |

A floor of 0.55 removes 29% of expansion output and keeps 95 to 99% of paraphrase-class variants. A floor of 0.70 without expansion drops about one in six paraphrase-class variants.

For perplexity, a ceiling of 200 to 300 works on clean seeds of medium length or longer. On short seeds (4 words or fewer) or disfluent ones, valid variants often exceed 10,000, so a ceiling will throw away good output.

My recommendation: run without filters, sort the CSV by similarity ascending and perplexity descending, look at what sits near your threshold, then filter.

## Installation

Requires Python 3.12.

```bash
git clone https://github.com/ellisdavenport/allo.git
cd allo
python3.12 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add a key for OpenAI or Anthropic:

```
LLM_PROVIDER=openai
LLM_MODEL=gpt-4o-mini
OPENAI_API_KEY=your_key_here
ANTHROPIC_API_KEY=your_key_here
```

`gpt-4o-mini` is the default; it follows the structural constraints well and is fast. For Anthropic, set `LLM_PROVIDER=anthropic` and `LLM_MODEL=claude-sonnet-4-6`.

The first run downloads `all-MiniLM-L6-v2`, DistilBERT, and GPT-2, which takes a few minutes. Later runs load from cache.

## Usage

```bash
python main.py --seed "turn off the lights" --n 10
```

Larger batch:

```bash
python main.py --seed "turn off the lights" --n 80 --temperature 0.9
```

Paraphrases only:

```bash
python main.py --seed "turn off the lights" --n 50 --no-expansion
```

Arguments:

```
--seed                    Seed utterance (required)
--n                       Variants per strategy (default: 10)
--temperature             LLM temperature, 0.0 to 1.0 (default: 0.9). Applies to
                          paraphrasing and expansion; constrained rewriting
                          always uses 0.4.
--output-dir              Output directory (default: output/)
--no-expansion            Turn off semantic expansion
--filter-min-similarity   Drop variants below this similarity (optional)
--filter-max-perplexity   Drop variants above this perplexity (optional)
```

Streamlit UI:

```bash
streamlit run app.py
```

The UI has sliders for every parameter, an expansion toggle, a strategy filter, and a CSV download.

## Output

Each run writes a timestamped CSV to `output/`:

```
seed,utterance,strategy,semantic_similarity,perplexity
turn off the lights,Please switch off the lights.,llm,0.8304,45.24
turn off the lights,Could you turn the lights off?,constrained:polar_question,0.8612,38.91
turn off the lights,Switch off the lights.,mlm,0.8941,52.17
turn off the lights,Dim the lights.,expansion,0.6730,29.44
...

# BATCH SUMMARY
total_variants,47
mean_semantic_similarity,0.7821
mean_perplexity,61.38
lexical_diversity_ttr,0.4102
```

For constrained rewrites, `strategy` includes the transform (`constrained:polar_question`), so you can filter by transform later.

## Score distributions by strategy

From 16,962 variants in the scoring ranges study.

**Semantic similarity:**

| strategy | p25 | median | p75 | p95 |
|:---|---:|---:|---:|---:|
| constrained | 0.82 | 0.89 | 0.93 | 0.98 |
| mlm_substitution | 0.77 | 0.87 | 0.94 | 0.99 |
| llm_paraphrase | 0.74 | 0.83 | 0.89 | 0.94 |
| expansion | 0.52 | 0.64 | 0.75 | 0.85 |

The three paraphrase strategies cluster at medians of 0.83 to 0.89. Expansion sits at 0.64, as intended.

**Perplexity:**

| strategy | p25 | median | p75 | p95 |
|:---|---:|---:|---:|---:|
| constrained | 60 | 99 | 186 | 661 |
| llm_paraphrase | 68 | 123 | 254 | 911 |
| mlm_substitution | 89 | 153 | 312 | 1175 |
| expansion | 86 | 154 | 328 | 1188 |

All four medians are in GPT-2's normal range for natural English. Constrained rewriting scores most fluent; MLM and expansion score least.

What low similarity means for each strategy:

| Strategy | Low similarity usually means |
|:---|:---|
| `llm_paraphrase` | Drift, or synonymy the embedding misses |
| `constrained:*` | The transform changed the surface form a lot |
| `mlm_substitution` | The swap changed meaning, often a named entity |
| `expansion` | Nothing; expansion variants are meant to differ |

MLM is the one strategy where high perplexity has a consistent cause: swapping one word without adjusting the syntax around it.

## Limitations

**MLM yield is capped by seed length.** The volume sweep found ceilings of about 48 variants for short seeds, 75 for medium, and no ceiling within `--n ≤ 100` for long seeds.

**MLM changes meaning more than similarity shows.** The LLM judge rated 75% of MLM variants at 2 or below for equivalence, despite a median similarity of 0.87. Don't use similarity alone to gate MLM output. See `evaluation/results/llm_judge/llm_judge.md`.

**Some transforms fail on some seeds.** At high `--n`, `polar_question` complies 75% of the time (failures are mostly seeds that are already questions) and `abbreviated_spoken` 72% (mostly seeds that are already short). Passive voice is hard to apply to seeds like *lights off*.

**LLM paraphrases drift at high temperature**, e.g. *dim the lights* from *turn off the lights*. Similarity scores catch this.

**Expansion is the least controlled strategy.** Some outputs are really paraphrases; others are unrelated. Check low-scoring expansion variants before using them.

**Short seeds run out of paraphrases.** Asking for 100 paraphrases of *turn it up* returns about 70. Yield is near 100% on long seeds and about 71% on short ones at `--n=100`.

## Evaluation

Everything is in `evaluation/`: methodology, runner scripts, notebooks, and results.

**Seed set.** 117 seeds stratified across 12 domains, 7 syntactic types, 3 registers, 12 lexical complexity axes, and 4 disfluency types. See `evaluation/seed_set_methodology.md`.

**Volume sweep** (`evaluation/results/volume_sweep/volume_sweep.md`). Output volume per strategy at six values of `--n` (5 to 100) on all 117 seeds: 2,808 observations. Found the MLM length ceiling, the LLM content ceiling on short seeds, and the compliance problems with `polar_question` and `abbreviated_spoken`.

**Scoring ranges** (`evaluation/results/scoring_ranges/scoring_ranges.md`). Similarity and perplexity distributions over 16,962 variants at `--n=50`. Found clear separation between paraphrase strategies and expansion, length effects in both metrics, and the three metric problems listed above.

**LLM-as-judge** (`evaluation/results/llm_judge/llm_judge.md`). Claude Haiku 4.5 with a locked rubric scored all ~17K variants for semantic equivalence and naturalness. It showed where the surface metrics are blind, especially MLM's equivalence problem. `prompt_revisions.md` covers the four transforms I revised based on the judge's findings.

Each study has a runner script in `evaluation/studies/`, a notebook that produces its figures and tables, and a writeup in `evaluation/results/`.

## Planned work

- **Confidence-gated MLM.** Only substitute where DistilBERT's top prediction is confident and its top 5 form a coherent synonym set, to fix the equivalence problem at generation time.
- **Configurable transforms.** Move the 15 constraints out of `generate.py` into YAML or the UI.
- **Expansion clustering.** Cluster expansion output to show which adjacent intents are covered and which are thin.
- **Local models.** Add Ollama so allo can run without an API key or on sensitive data.
- **Packaging.** Add `pyproject.toml` with a console entry point.

## Project structure

```
allo/
├── allo/
│   ├── __init__.py
│   ├── generate.py     # generation strategies and LLM client
│   ├── evaluate.py     # similarity, perplexity, lexical diversity
│   └── output.py       # CSV writing
├── evaluation/
│   ├── allo_seed_set.csv           # 117-seed test set
│   ├── seed_set_methodology.md     # seed set design and schema
│   ├── studies/                    # runner scripts and notebooks
│   └── results/                    # figures, summaries, writeups
├── tests/
│   ├── test_generate.py
│   └── test_evaluate.py
├── app.py              # Streamlit UI
├── main.py             # CLI
├── requirements.txt
├── .env.example
├── .env                # API keys (not committed)
└── .gitignore
```

## License

MIT
