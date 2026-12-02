# Seed set methodology

This records how I built `allo_seed_set.csv`, the seed set used for all of allo's evaluation studies, so the set can be understood and reproduced without outside context.

## Purpose

The seed set is the shared input for every evaluation study, so findings can be compared across them. It supports:

- measuring output volume per strategy across seed types
- evaluating the prompts for LLM paraphrasing, constrained rewriting, and expansion
- batch size and temperature experiments
- documenting similarity and perplexity ranges per strategy
- a planned study of how perplexity relates to fluency

## Design principles

**Stratified, not convenience, sampling.** I chose seeds to cover each dimension deliberately (domain, syntactic type, register, lexical complexity, length, disfluency), so findings describe a range of utterance types rather than one sample's quirks.

**Syntactic types in rough real-world proportion, with a floor.** Types are weighted by how often they roughly occur in voice assistant and conversational AI use. Imperatives and indirect requests dominate, as they do in practice. Every type has at least 3 seeds.

**Domains weighted by real-world frequency.** High-traffic voice assistant domains (smart home, calendar and reminders, communication, media) get more seeds; narrow domains get fewer.

**Natural combinations only.** I avoided domain and syntactic-type pairings that would sound forced. Seeds that were hard to categorize are flagged in the notes column.

**Realistic utterances.** The set reflects what actually shows up in NLU training pipelines, including a few disfluent seeds.

## Schema

| Column | Description |
|---|---|
| `id` | Integer ID (1 to 117) |
| `seed` | Utterance text |
| `domain` | Domain (below) |
| `syntactic_type` | Main syntactic structure (below) |
| `register` | `formal`, `neutral`, or `colloquial` |
| `lexical_complexity` | One or more complexity tags (below), semicolon-separated |
| `utterance_length` | `short`, `medium`, or `long`, assigned by judgment rather than a word-count rule. Whitespace word counts: short 2 to 9, medium 7 to 12, long 13 to 20; short and medium overlap at 7 to 9 words. |
| `notes` | Ambiguous categorizations, pragmatic properties, review flags |
| `speech_phenomena` | Disfluency type, or empty for clean speech |

## Domains

| Domain | Seeds | Notes |
|---|---|---|
| `smart_home` | 11 | Wide range of actions, high real-world frequency |
| `calendar` | 11 | Includes timers and alarms; varied time references |
| `communication` | 10 | Calls, messages, email, voicemail |
| `media` | 10 | Music, video, podcasts |
| `shopping` | 9 | Browse, track, return, subscribe, cancel |
| `navigation` | 8 | Directions, routing, points of interest |
| `weather_info` | 8 | Weather and general information questions |
| `health` | 8 | Logging, tracking, appointments, wellness |
| `finance` | 7 | Balances, transfers, transactions, disputes |
| `travel` | 7 | Flights, hotels, transport schedules |
| `contact_center` | 6 | Generic contact center intents |
| `entertainment_trivia` | 5 | Information questions with presuppositions; biographical facts |

Timers and alarms are under `calendar`.

Contact center seeds are generic ("I want to cancel my account", "my order hasn't arrived"), not tied to a vertical such as pharmacy, insurance, or banking.

Entertainment trivia is included for its pragmatic profile, not for breadth. With 5 seeds, treat its results as exploratory.

## Syntactic types

| Type | Approx. share | Description |
|---|---|---|
| `imperative` | ~35% | Direct commands and requests |
| `indirect_request` | ~20% | Statements of need or desire ("I need...", "I'd like...") |
| `polar_question` | ~12% | Yes/no questions |
| `wh_question` | ~12% | Information questions |
| `declarative` | ~8% | Statements that imply an action or intent |
| `embedded_declarative` | ~8% | Subordinate-clause structures ("I was hoping you could...") |
| `fragment` | ~5% | Reduced or telegraphic utterances ("lights off") |
| `multi_intent` | spread across types | Two distinct intents in one utterance |

These shares are my judgment from working on production NLU and voice assistant systems, not from a corpus or published study. They are meant to be plausible, not measured.

Multi-intent isn't a separate syntactic type; it's tagged as `multi_intent` in `lexical_complexity`.

## Lexical complexity tags

| Tag | Description |
|---|---|
| `simple` | Common vocabulary, nothing notable |
| `phrasal_verb` | Phrasal verb ("turn off", "pick up") |
| `morphological_complexity` | Derived or complex forms ("reschedule", "discontinue") |
| `syntactic_embedding` | Embedded or subordinate clause |
| `referential_complexity` | Pronouns or references that need context |
| `named_entity` | Proper noun (person, place, product, organization) |
| `low_freq_vocab` | Less common but natural words ("dispute", "aisle", "voicemail") |
| `temporal_reference` | Time expression ("tomorrow", "next Friday", "when I get home") |
| `multi_intent` | Two distinct intents |
| `negation` | Negation that affects meaning |
| `conditional` | Conditional or hypothetical |
| `pragmatic_indirect` | Implied intent ("it's cold in here" meaning adjust the thermostat) |

## Register

- `formal`: polite, complete sentences, as to a stranger or in a professional setting
- `neutral`: ordinary everyday speech
- `colloquial`: casual, reduced, or informal, including telegraphic utterances

Very reduced speech ("lights off", "call call mom") counts as `colloquial`, not a separate level.

## Utterance length

Length labels were assigned by judgment, not by a word-count rule. Long is a clean cut at 13+ words; short and medium overlap at 7 to 9 words.

| Band | Seeds | Words (whitespace) | Notes |
|---|---|---|---|
| `short` | 63 | 2 to 9 | Relevant to the MLM ceiling analysis |
| `medium` | 34 | 7 to 12 | |
| `long` | 20 | 13 to 20 | Tests embedding and constrained-rewriting compliance |

## Disfluencies

Ten seeds contain spoken disfluencies. I made them by replacing neutral seeds in high-frequency domains with disfluent versions.

| Type | Count | Description |
|---|---|---|
| `filled_pause` | 3 | "um" or "uh" at the start or in the middle |
| `self_correction` | 2 | Speaker repairs a word, phrase, or destination |
| `repetition` | 2 | A word or phrase is repeated |
| `false_start` | 3 | Speaker starts one structure and restarts with another |

Ten seeds are enough to see whether allo handles disfluent input reasonably, but not enough for firm conclusions about each strategy on disfluent speech.

## Limitations

**Mostly clean speech.** 94 of 117 seeds are clean and well-formed. The set doesn't cover the full range of disfluency, non-native speech, or code-switching found in real deployments.

**No code-switching.** There are no mixed-language seeds yet.

**Formal register is concentrated** in a few domains (finance, travel, contact center).

**Sparse domains.** Entertainment trivia (5) and contact center (6) results are exploratory.

**Labels not yet validated.** I assigned all labels myself, including length, which follows no strict word-count rule. A second annotator and an agreement measure are planned, starting with the seeds flagged in the notes column.

## Version history

| Version | Date | Changes |
|---|---|---|
| v1 | April 2026 | 117 seeds with 9 metadata columns. The long bucket grew from 3 to 20 seeds after the original 100-seed set proved too thin for length analysis. |

## Planned work

- Second annotator and agreement measure (Cohen's κ or Krippendorff's α)
- More disfluent seeds
- Code-switching seeds
- Check the syntactic shares against a corpus
- New domains (accessibility, smart office, automotive)
